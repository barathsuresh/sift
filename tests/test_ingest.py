"""Tests for sift.ingest — repo walking, gitignore filtering, and the
incremental git-diff logic. Uses real (local, no-network) git repos in
tmp_path rather than mocking subprocess, since the diff/rename/untracked
parsing logic is exactly the part worth exercising for real."""

from __future__ import annotations

import subprocess
import uuid
from pathlib import Path

import pytest

from sift import db, embedder
from sift.ingest import (
    RepoLockedError,
    get_changed_or_deleted_files,
    get_git_sha,
    get_head_sha,
    ingest_repo,
    walk_repo,
)


def _git(repo_path: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo_path), check=True, capture_output=True)


def _init_repo(repo_path: Path) -> None:
    _git(repo_path, "init", "-q")
    _git(repo_path, "config", "user.email", "test@example.com")
    _git(repo_path, "config", "user.name", "Test")


def test_walk_repo_has_no_extension_filter(tmp_path):
    # any non-ignored file is walked -- chunk_file decides tree-sitter
    # vs. generic-text vs. binary, not walk_repo
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "notes.txt").write_text("not code\n")
    (tmp_path / "c.go").write_text("package main\n")

    found = {p.name for p in walk_repo(tmp_path)}
    assert found == {"a.py", "notes.txt", "c.go"}


def test_walk_repo_skips_always_ignored_dirs(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    vendored = tmp_path / "node_modules"
    vendored.mkdir()
    (vendored / "lib.js").write_text("x = 1\n")

    found = {str(p.relative_to(tmp_path)) for p in walk_repo(tmp_path)}
    assert found == {"a.py"}


def test_walk_repo_respects_gitignore(tmp_path):
    (tmp_path / ".gitignore").write_text("ignored/\nsecret.py\n")
    (tmp_path / "secret.py").write_text("x = 1\n")
    (tmp_path / "kept.py").write_text("x = 1\n")
    ignored_dir = tmp_path / "ignored"
    ignored_dir.mkdir()
    (ignored_dir / "also_ignored.py").write_text("x = 1\n")

    found = {p.name for p in walk_repo(tmp_path)}
    assert found == {"kept.py", ".gitignore"}


def test_walk_repo_always_skips_dot_git(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.py").write_text("x = 1\n")

    found = {str(p.relative_to(tmp_path)) for p in walk_repo(tmp_path)}
    assert all(".git" not in part for part in found)


def test_get_git_sha_matches_git_hash_object(tmp_path):
    file_path = tmp_path / "a.py"
    file_path.write_text("x = 1\n")

    expected = subprocess.run(
        ["git", "hash-object", str(file_path)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert get_git_sha(tmp_path, file_path) == expected


def test_get_head_sha_none_when_no_commits(tmp_path):
    _init_repo(tmp_path)
    assert get_head_sha(tmp_path) is None


def test_get_head_sha_returns_commit_after_commit(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", "a.py")
    _git(tmp_path, "commit", "-q", "-m", "init")

    sha = get_head_sha(tmp_path)
    assert sha is not None
    assert len(sha) == 40


def test_get_changed_or_deleted_files_detects_modify_add_delete(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "keep.py").write_text("x = 1\n")
    (tmp_path / "modify.py").write_text("x = 1\n")
    (tmp_path / "remove.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base_sha = get_head_sha(tmp_path)

    (tmp_path / "modify.py").write_text("x = 2\n")
    (tmp_path / "remove.py").unlink()
    (tmp_path / "added.py").write_text("x = 3\n")

    changed_or_added, deleted = get_changed_or_deleted_files(tmp_path, base_sha)

    assert "modify.py" in changed_or_added
    assert "added.py" in changed_or_added
    assert "keep.py" not in changed_or_added
    assert deleted == ["remove.py"]


def test_get_changed_or_deleted_files_treats_rename_as_delete_plus_add(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "old_name.py").write_text("x = 1\n" * 5)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base_sha = get_head_sha(tmp_path)

    (tmp_path / "old_name.py").rename(tmp_path / "new_name.py")
    _git(tmp_path, "add", "-A")

    changed_or_added, deleted = get_changed_or_deleted_files(tmp_path, base_sha)

    assert "new_name.py" in changed_or_added
    assert "old_name.py" in deleted


def test_get_changed_or_deleted_files_has_no_extension_filter(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base_sha = get_head_sha(tmp_path)

    (tmp_path / "notes.txt").write_text("hello\n")

    changed_or_added, _ = get_changed_or_deleted_files(tmp_path, base_sha)
    assert changed_or_added == ["notes.txt"]


def test_get_changed_or_deleted_files_filters_ignored_dirs(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    base_sha = get_head_sha(tmp_path)

    vendored = tmp_path / "node_modules"
    vendored.mkdir()
    (vendored / "lib.js").write_text("x = 1\n")

    changed_or_added, _ = get_changed_or_deleted_files(tmp_path, base_sha)
    assert changed_or_added == []


@pytest.fixture
def cleanup_repo():
    """Deletes the named repo (cascades to its chunks) after the test,
    regardless of pass/fail, since ingest_repo hits the real Postgres
    instance -- these tests must not leave rows behind."""
    names: list[str] = []
    yield names
    conn = db.get_connection()
    try:
        for name in names:
            repo_id = db.get_repo_id(conn, name)
            if repo_id is not None:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM repos WHERE id = %s", (repo_id,))
                conn.commit()
    finally:
        conn.close()


def test_ingest_repo_rejects_concurrent_index_of_same_repo(tmp_path, cleanup_repo):
    (tmp_path / "a.py").write_text("def foo():\n    pass\n")
    repo_name = f"sift-test-lock-{uuid.uuid4().hex[:12]}"
    cleanup_repo.append(repo_name)

    # Simulate a concurrent `sift index` already in flight: acquire the
    # repo's advisory lock on a separate connection and hold it open.
    holder_conn = db.get_connection()
    try:
        repo_id = db.upsert_repo(holder_conn, repo_name)
        assert db.try_advisory_lock(holder_conn, repo_id) is True

        with pytest.raises(RepoLockedError):
            ingest_repo(tmp_path, repo_name)
    finally:
        db.advisory_unlock(holder_conn, repo_id)
        holder_conn.close()


def test_ingest_repo_releases_lock_after_finishing(tmp_path, cleanup_repo):
    (tmp_path / "a.py").write_text("def foo():\n    pass\n")
    repo_name = f"sift-test-lock-{uuid.uuid4().hex[:12]}"
    cleanup_repo.append(repo_name)

    repo_id, total_chunks, skipped = ingest_repo(tmp_path, repo_name)
    assert total_chunks >= 1

    # Lock must be free again -- a second real index run right after
    # should succeed, not raise RepoLockedError.
    repo_id2, total_chunks2, _ = ingest_repo(tmp_path, repo_name, force=True)
    assert repo_id2 == repo_id
    assert total_chunks2 >= 1


def test_ingest_repo_resumes_without_wiping_embeddings(tmp_path, cleanup_repo):
    """An interrupted full index (chunks written, last_indexed_sha not yet
    recorded) must resume on re-run: unchanged files keep their rows and
    any embeddings already computed, instead of being deleted + re-chunked
    back to NULL."""
    (tmp_path / "a.py").write_text("def foo():\n    return 1\n")
    _init_repo(tmp_path)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    repo_name = f"sift-test-resume-{uuid.uuid4().hex[:12]}"
    cleanup_repo.append(repo_name)

    repo_id, _, _ = ingest_repo(tmp_path, repo_name)

    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM chunks WHERE repo_id = %s LIMIT 1", (repo_id,)
            )
            chunk_id = cur.fetchone()[0]
        db.update_chunk_embeddings(conn, [(chunk_id, [0.1] * embedder.EMBEDDING_DIM)])
        # Simulate the interrupted run: rows exist but the run never got
        # far enough to record last_indexed_sha.
        db.update_last_indexed_sha(conn, repo_id, None)
    finally:
        conn.close()

    ingest_repo(tmp_path, repo_name)  # re-run, must resume not wipe

    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM chunks "
                "WHERE id = %s AND embedding IS NOT NULL",
                (chunk_id,),
            )
            assert cur.fetchone()[0] == 1  # same row, embedding preserved
    finally:
        conn.close()

    # force=True must still re-chunk: the row is recreated, so the old id
    # (and its embedding) is gone.
    ingest_repo(tmp_path, repo_name, force=True)
    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM chunks WHERE id = %s", (chunk_id,))
            assert cur.fetchone()[0] == 0
    finally:
        conn.close()
