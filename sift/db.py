"""Database layer for sift.

Manages connections to Postgres (via psycopg) and stores/retrieves code
chunks and their embeddings, likely using pgvector for similarity
search. Schema lives in migrations/001_init.sql.
"""

from __future__ import annotations

import os
from typing import Optional

import psycopg
from psycopg import sql

from sift.generator import _read_config, _write_config

CHUNK_UPSERT_BATCH_SIZE = 500
DEFAULT_DATABASE_URL = "postgresql://sift:sift@localhost:5432/sift"


def _load_saved_database_url() -> Optional[str]:
    return _read_config().get("database_url")


def save_database_url(database_url: str) -> None:
    """Persist database_url for future sessions."""
    data = _read_config()
    data["database_url"] = database_url
    _write_config(data)


def clear_database_url() -> None:
    """Remove any saved DATABASE_URL, reverting to env var / default."""
    data = _read_config()
    data.pop("database_url", None)
    _write_config(data)
    os.environ.pop("DATABASE_URL", None)


def get_database_url() -> Optional[str]:
    """Resolve the active DATABASE_URL: env var > saved config > hardcoded default."""
    return (
        os.environ.get("DATABASE_URL") or _load_saved_database_url() or DEFAULT_DATABASE_URL
    )


def load_saved_active_repo() -> Optional[str]:
    """Last repo name switched to via /repo or /index, so a new REPL
    session resumes where the previous one left off."""
    return _read_config().get("active_repo")


def save_active_repo(repo_name: str) -> None:
    """Persist repo_name as the active repo for future REPL sessions."""
    data = _read_config()
    data["active_repo"] = repo_name
    _write_config(data)


def clear_active_repo() -> None:
    """Forget the saved active repo (new sessions start unset)."""
    data = _read_config()
    data.pop("active_repo", None)
    _write_config(data)


_CHUNK_COLUMNS = [
    "repo_id",
    "file_path",
    "function_name",
    "class_name",
    "language",
    "start_line",
    "end_line",
    "git_sha",
    "content",
    "embedding",
]


def get_connection() -> psycopg.Connection:
    """Open a new connection to Postgres using DATABASE_URL (env > saved
    config > default), matching the precedence used for the NVIDIA API
    key and chat model."""
    return psycopg.connect(get_database_url())


def try_advisory_lock(conn: psycopg.Connection, key: int) -> bool:
    """Attempt to acquire a session-level Postgres advisory lock scoped
    to key (e.g. a repo id), without blocking. Returns True if
    acquired. Used so two concurrent `sift index` runs on the same repo
    don't interleave delete/upsert calls against the same rows —
    the second one fails fast instead of racing the first."""
    with conn.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (key,))
        return cur.fetchone()[0]


def advisory_unlock(conn: psycopg.Connection, key: int) -> None:
    """Release a lock acquired via try_advisory_lock. (Postgres also
    releases session-level advisory locks automatically when the
    connection closes, so this is a courtesy for faster reuse within
    a long-lived connection, not the only thing preventing a leak.)"""
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_unlock(%s)", (key,))


def upsert_repo(conn: psycopg.Connection, name: str, url: Optional[str] = None) -> int:
    """Insert or update a repo by unique name, returning its id."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO repos (name, url)
            VALUES (%s, %s)
            ON CONFLICT (name) DO UPDATE SET url = EXCLUDED.url
            RETURNING id
            """,
            (name, url),
        )
        repo_id = cur.fetchone()[0]
    conn.commit()
    return repo_id


def list_repo_names(conn: psycopg.Connection) -> list[str]:
    """Return all indexed repo names, for REPL autocomplete."""
    with conn.cursor() as cur:
        cur.execute("SELECT name FROM repos ORDER BY name")
        return [row[0] for row in cur.fetchall()]


def get_repo_id(conn: psycopg.Connection, name: str) -> Optional[int]:
    """Look up a repo's id by its unique name, or None if not found."""
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM repos WHERE name = %s", (name,))
        row = cur.fetchone()
        return row[0] if row else None


def get_last_indexed_sha(conn: psycopg.Connection, repo_id: int) -> Optional[str]:
    """Return the git commit sha this repo was last indexed at, or None."""
    with conn.cursor() as cur:
        cur.execute("SELECT last_indexed_sha FROM repos WHERE id = %s", (repo_id,))
        row = cur.fetchone()
        return row[0] if row else None


def update_last_indexed_sha(conn: psycopg.Connection, repo_id: int, sha: Optional[str]) -> None:
    """Record the git commit sha a repo was just indexed at."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE repos SET last_indexed_sha = %s WHERE id = %s",
            (sha, repo_id),
        )
    conn.commit()


def upsert_chunks(conn: psycopg.Connection, repo_id: int, chunks: list[dict]) -> None:
    """Insert or update chunks for a repo in batches.

    Conflicts on (repo_id, file_path, start_line, git_sha) update the
    row in place rather than inserting duplicates.
    """
    if not chunks:
        return

    with conn.cursor() as cur:
        for offset in range(0, len(chunks), CHUNK_UPSERT_BATCH_SIZE):
            batch = chunks[offset : offset + CHUNK_UPSERT_BATCH_SIZE]

            row_placeholders = []
            params: list = []
            for chunk in batch:
                row_placeholders.append(
                    "(" + ", ".join(["%s"] * len(_CHUNK_COLUMNS)) + ")"
                )
                params.append(repo_id)
                params.extend(chunk.get(col) for col in _CHUNK_COLUMNS[1:])

            batch_stmt = sql.SQL(
                """
                INSERT INTO chunks ({columns})
                VALUES {values}
                ON CONFLICT (repo_id, file_path, start_line, git_sha) DO UPDATE SET
                    function_name = EXCLUDED.function_name,
                    class_name = EXCLUDED.class_name,
                    language = EXCLUDED.language,
                    end_line = EXCLUDED.end_line,
                    content = EXCLUDED.content,
                    embedding = EXCLUDED.embedding,
                    updated_at = now()
                """
            ).format(
                columns=sql.SQL(", ").join(sql.Identifier(c) for c in _CHUNK_COLUMNS),
                values=sql.SQL(", ").join(sql.SQL(p) for p in row_placeholders),
            )
            cur.execute(batch_stmt, params)

    conn.commit()


def delete_chunks_for_file(conn: psycopg.Connection, repo_id: int, file_path: str) -> None:
    """Delete all stored chunks for a given repo + file path."""
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM chunks WHERE repo_id = %s AND file_path = %s",
            (repo_id, file_path),
        )
    conn.commit()


def count_chunks_at_sha(
    conn: psycopg.Connection, repo_id: int, file_path: str, git_sha: str
) -> int:
    """How many chunks are already stored for this repo + file at exactly
    git_sha. Non-zero means the file was fully chunked at its current
    content, so a re-index can skip re-processing it (and keep any
    embeddings already computed for those rows)."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM chunks "
            "WHERE repo_id = %s AND file_path = %s AND git_sha = %s",
            (repo_id, file_path, git_sha),
        )
        return cur.fetchone()[0]


def count_chunks_missing_embedding(conn: psycopg.Connection, repo_id: int) -> int:
    """Count chunks in this repo with no embedding yet."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM chunks WHERE repo_id = %s AND embedding IS NULL",
            (repo_id,),
        )
        return cur.fetchone()[0]


def get_chunks_missing_embedding(conn: psycopg.Connection, repo_id: int) -> list[dict]:
    """Fetch id + content for chunks in this repo with no embedding yet."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, content FROM chunks WHERE repo_id = %s AND embedding IS NULL",
            (repo_id,),
        )
        return [{"id": row[0], "content": row[1]} for row in cur.fetchall()]


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vector) + "]"


def update_chunk_embeddings(
    conn: psycopg.Connection, updates: list[tuple[int, list[float]]]
) -> None:
    """Batch-update chunks.embedding for the given (chunk_id, vector) pairs."""
    if not updates:
        return

    with conn.cursor() as cur:
        for offset in range(0, len(updates), CHUNK_UPSERT_BATCH_SIZE):
            batch = updates[offset : offset + CHUNK_UPSERT_BATCH_SIZE]

            row_placeholders = []
            params: list = []
            for chunk_id, vector in batch:
                row_placeholders.append("(%s::bigint, %s::halfvec)")
                params.append(chunk_id)
                params.append(vector_literal(vector))

            stmt = sql.SQL(
                """
                UPDATE chunks AS c
                SET embedding = v.embedding, updated_at = now()
                FROM (VALUES {values}) AS v(id, embedding)
                WHERE c.id = v.id
                """
            ).format(values=sql.SQL(", ").join(sql.SQL(p) for p in row_placeholders))
            cur.execute(stmt, params)

    conn.commit()
