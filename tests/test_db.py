"""Integration tests for sift.db against a real local Postgres (the
docker-compose pgvector instance) -- these are the actual SQL
statements the app runs, not mocks of them. Uses a uniquely-named test
repo, cleaned up (cascades to its chunks via FK) after every test so
nothing here touches real indexed data.
"""

from __future__ import annotations

import uuid

import pytest

from sift import db

EMBEDDING_DIM = 2048


@pytest.fixture
def conn():
    connection = db.get_connection()
    yield connection
    connection.close()


@pytest.fixture
def repo_name():
    return f"sift-test-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def repo_id(conn, repo_name):
    repo_id = db.upsert_repo(conn, repo_name, url=None)
    yield repo_id
    with conn.cursor() as cur:
        cur.execute("DELETE FROM repos WHERE id = %s", (repo_id,))
    conn.commit()


def _chunk(file_path="a.py", start_line=1, end_line=5, content="def foo(): pass", git_sha="sha1"):
    return {
        "file_path": file_path,
        "function_name": "foo",
        "class_name": None,
        "language": "python",
        "start_line": start_line,
        "end_line": end_line,
        "git_sha": git_sha,
        "content": content,
        "embedding": None,
    }


def test_upsert_repo_creates_and_returns_id(conn, repo_name):
    repo_id = db.upsert_repo(conn, repo_name, url="https://example.com")
    try:
        assert isinstance(repo_id, int)
        assert db.get_repo_id(conn, repo_name) == repo_id
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM repos WHERE id = %s", (repo_id,))
        conn.commit()


def test_upsert_repo_updates_url_on_conflict(conn, repo_name):
    first_id = db.upsert_repo(conn, repo_name, url="https://old.example.com")
    second_id = db.upsert_repo(conn, repo_name, url="https://new.example.com")
    try:
        assert first_id == second_id
        with conn.cursor() as cur:
            cur.execute("SELECT url FROM repos WHERE id = %s", (first_id,))
            assert cur.fetchone()[0] == "https://new.example.com"
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM repos WHERE id = %s", (first_id,))
        conn.commit()


def test_get_repo_id_returns_none_for_unknown_name(conn):
    assert db.get_repo_id(conn, "definitely-not-a-real-repo-name") is None


def test_list_repo_names_includes_created_repo(conn, repo_id, repo_name):
    assert repo_name in db.list_repo_names(conn)


def test_last_indexed_sha_roundtrip(conn, repo_id):
    assert db.get_last_indexed_sha(conn, repo_id) is None
    db.update_last_indexed_sha(conn, repo_id, "abc123")
    assert db.get_last_indexed_sha(conn, repo_id) == "abc123"


def test_upsert_chunks_stores_rows(conn, repo_id):
    chunks = [_chunk(start_line=1), _chunk(start_line=10, git_sha="sha2")]
    db.upsert_chunks(conn, repo_id, chunks)

    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks WHERE repo_id = %s", (repo_id,))
        assert cur.fetchone()[0] == 2


def test_upsert_chunks_empty_list_is_a_noop(conn, repo_id):
    db.upsert_chunks(conn, repo_id, [])
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks WHERE repo_id = %s", (repo_id,))
        assert cur.fetchone()[0] == 0


def test_upsert_chunks_conflict_updates_in_place(conn, repo_id):
    original = _chunk(content="def foo(): pass", git_sha="sha1", start_line=1)
    db.upsert_chunks(conn, repo_id, [original])

    updated = _chunk(content="def foo(): return 42", git_sha="sha1", start_line=1)
    db.upsert_chunks(conn, repo_id, [updated])

    with conn.cursor() as cur:
        cur.execute(
            "SELECT count(*), max(content) FROM chunks WHERE repo_id = %s", (repo_id,)
        )
        count, content = cur.fetchone()
        assert count == 1  # updated in place, not duplicated
        assert content == "def foo(): return 42"


def test_delete_chunks_for_file_only_deletes_that_file(conn, repo_id):
    db.upsert_chunks(
        conn,
        repo_id,
        [_chunk(file_path="keep.py", git_sha="s1"), _chunk(file_path="remove.py", git_sha="s2")],
    )
    db.delete_chunks_for_file(conn, repo_id, "remove.py")

    with conn.cursor() as cur:
        cur.execute(
            "SELECT file_path FROM chunks WHERE repo_id = %s", (repo_id,)
        )
        remaining = [row[0] for row in cur.fetchall()]
    assert remaining == ["keep.py"]


def test_count_and_get_chunks_missing_embedding(conn, repo_id):
    db.upsert_chunks(
        conn,
        repo_id,
        [_chunk(file_path="a.py", git_sha="s1"), _chunk(file_path="b.py", git_sha="s2")],
    )
    assert db.count_chunks_missing_embedding(conn, repo_id) == 2

    pending = db.get_chunks_missing_embedding(conn, repo_id)
    assert len(pending) == 2
    assert {row["content"] for row in pending} == {"def foo(): pass"}


def test_update_chunk_embeddings_writes_vectors_and_clears_pending_count(conn, repo_id):
    db.upsert_chunks(
        conn,
        repo_id,
        [_chunk(file_path="a.py", git_sha="s1"), _chunk(file_path="b.py", git_sha="s2")],
    )
    pending = db.get_chunks_missing_embedding(conn, repo_id)
    assert len(pending) == 2

    vector = [0.001 * i for i in range(EMBEDDING_DIM)]
    updates = [(row["id"], vector) for row in pending]
    db.update_chunk_embeddings(conn, updates)

    assert db.count_chunks_missing_embedding(conn, repo_id) == 0


def test_update_chunk_embeddings_empty_list_is_a_noop(conn, repo_id):
    db.update_chunk_embeddings(conn, [])  # must not raise


def test_vector_literal_format():
    literal = db.vector_literal([1.0, 2.5, -3.0])
    assert literal == "[1.0,2.5,-3.0]"


def test_advisory_lock_blocks_second_holder_same_key(repo_id):
    conn_a = db.get_connection()
    conn_b = db.get_connection()
    try:
        assert db.try_advisory_lock(conn_a, repo_id) is True
        assert db.try_advisory_lock(conn_b, repo_id) is False  # already held
    finally:
        db.advisory_unlock(conn_a, repo_id)
        conn_a.close()
        conn_b.close()


def test_advisory_lock_released_after_unlock(repo_id):
    conn_a = db.get_connection()
    conn_b = db.get_connection()
    try:
        assert db.try_advisory_lock(conn_a, repo_id) is True
        db.advisory_unlock(conn_a, repo_id)
        assert db.try_advisory_lock(conn_b, repo_id) is True  # free now
        db.advisory_unlock(conn_b, repo_id)
    finally:
        conn_a.close()
        conn_b.close()


def test_advisory_lock_different_keys_dont_conflict(repo_id):
    conn_a = db.get_connection()
    conn_b = db.get_connection()
    try:
        other_key = repo_id + 999999
        assert db.try_advisory_lock(conn_a, repo_id) is True
        assert db.try_advisory_lock(conn_b, other_key) is True
    finally:
        db.advisory_unlock(conn_a, repo_id)
        db.advisory_unlock(conn_b, other_key)
        conn_a.close()
        conn_b.close()


def test_upsert_repo_cascades_delete_to_chunks(conn):
    name = f"sift-test-cascade-{uuid.uuid4().hex[:12]}"
    repo_id = db.upsert_repo(conn, name)
    db.upsert_chunks(conn, repo_id, [_chunk()])

    with conn.cursor() as cur:
        cur.execute("DELETE FROM repos WHERE id = %s", (repo_id,))
    conn.commit()

    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks WHERE repo_id = %s", (repo_id,))
        assert cur.fetchone()[0] == 0
