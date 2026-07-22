"""Ingestion pipeline for sift.

Walks a target codebase (respecting .gitignore-style rules via pathspec),
reads source files, hands them to the chunker, embeds the resulting
chunks, and stores them via db.py.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Callable, Iterator, Optional

import pathspec

from sift import chunker, db


class RepoLockedError(RuntimeError):
    """Raised when another process is already running `sift index` on
    this same repo (see db.try_advisory_lock)."""


# No extension whitelist anymore: chunker.chunk_file handles any
# tree-sitter-mapped language *and* falls back to generic text chunking
# for everything else, so any non-binary file is indexable. These dirs
# are skipped even when not gitignored (vendored/generated code is
# often committed, not ignored) since indexing them is pure noise.
ALWAYS_IGNORE_DIRS = {
    ".git",
    "node_modules",
    "vendor",
    "dist",
    "build",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "target",  # rust/java build output
}

# Files larger than this are skipped (tallied as "too large") rather
# than indexed — generated lockfiles, minified bundles, and data dumps
# can be tens of MB and would blow the embedding budget/rate limit for
# a single file that's not meaningfully "code" to chunk anyway.
MAX_FILE_SIZE_BYTES = 1_000_000


def _load_gitignore_spec(repo_path: Path) -> pathspec.GitIgnoreSpec:
    gitignore_path = repo_path / ".gitignore"
    if not gitignore_path.is_file():
        return pathspec.GitIgnoreSpec.from_lines([])
    with gitignore_path.open("r", encoding="utf-8", errors="ignore") as f:
        return pathspec.GitIgnoreSpec.from_lines(f)


def walk_repo(repo_path: str | Path) -> Iterator[Path]:
    """Yield every file path under repo_path — no extension filter, any
    non-binary file is indexable (see chunker.chunk_file's generic-text
    fallback). Skips anything matched by the repo's root .gitignore,
    ALWAYS_IGNORE_DIRS, and files over MAX_FILE_SIZE_BYTES.
    """
    repo_path = Path(repo_path).resolve()
    spec = _load_gitignore_spec(repo_path)

    for dirpath, dirnames, filenames in os.walk(repo_path):
        current_dir = Path(dirpath)
        dirnames[:] = [
            d
            for d in dirnames
            if d not in ALWAYS_IGNORE_DIRS
            and not spec.match_file(
                str((current_dir / d).relative_to(repo_path)) + "/"
            )
        ]

        for filename in filenames:
            file_path = current_dir / filename
            rel_path = file_path.relative_to(repo_path)
            if spec.match_file(str(rel_path)):
                continue
            yield file_path


def get_git_sha(repo_path: str | Path, file_path: str | Path) -> str:
    """Return the current git blob SHA for file_path.

    Computed via `git hash-object`, so it reflects the file's current
    on-disk content whether or not it has been staged/committed.

    Falls back to a content hash (prefixed "sha256:" so it's never
    mistaken for a real 40-char git blob SHA) when repo_path isn't a
    git working tree at all, or git isn't available — otherwise every
    single file in a non-git codebase would fail this call and
    `ingest_repo` would silently store zero chunks for the whole repo
    while still reporting "Indexed" success.
    """
    result = subprocess.run(
        ["git", "hash-object", str(file_path)],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return result.stdout.strip()
    return "sha256:" + hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def get_head_sha(repo_path: str | Path) -> Optional[str]:
    """Return the current HEAD commit sha for repo_path, or None if
    this isn't a git repo / has no commits."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _is_ignored_path(rel_path: str) -> bool:
    return any(part in ALWAYS_IGNORE_DIRS for part in Path(rel_path).parts)


def get_changed_or_deleted_files(
    repo_path: str | Path,
    last_indexed_sha: str,
) -> tuple[list[str], list[str]]:
    """Diff the working tree against last_indexed_sha.

    Returns (changed_or_added, deleted) as repo-relative path strings,
    filtered by ALWAYS_IGNORE_DIRS. Renames are treated as a delete of
    the old path plus an add of the new one. Untracked (new,
    uncommitted) files are included via `git ls-files --others`. Both
    `git diff` and `git ls-files` already respect .gitignore.
    """
    repo_path = Path(repo_path).resolve()

    changed_or_added: set[str] = set()
    deleted: set[str] = set()

    diff = subprocess.run(
        ["git", "diff", "--name-status", last_indexed_sha],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        check=True,
    )
    for line in diff.stdout.splitlines():
        if not line:
            continue
        parts = line.split("\t")
        status = parts[0]
        if status.startswith("R"):
            old_path, new_path = parts[1], parts[2]
            deleted.add(old_path)
            changed_or_added.add(new_path)
        elif status == "D":
            deleted.add(parts[1])
        else:
            changed_or_added.add(parts[1])

    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        check=True,
    )
    for line in untracked.stdout.splitlines():
        if line:
            changed_or_added.add(line)

    changed_or_added = {p for p in changed_or_added if not _is_ignored_path(p)}
    deleted = {p for p in deleted if not _is_ignored_path(p)}

    return sorted(changed_or_added), sorted(deleted)


def _process_file(
    conn,
    repo_path: Path,
    repo_id: int,
    rel_path: str,
    force: bool = False,
) -> tuple[int, Optional[str]]:
    """Delete + re-chunk + re-upsert a single file.

    Returns (chunks_stored, skip_reason) — skip_reason is None on
    success, else a short category string for the caller to tally and
    report, instead of silently returning 0 with no visibility into
    why a file contributed nothing.

    Resume: unless force=True, a file already chunked at its current
    blob SHA is left untouched (rows and any computed embeddings kept),
    so re-running an interrupted full index picks up where it stopped
    instead of deleting and re-embedding everything from scratch.
    """
    file_path = repo_path / rel_path

    try:
        if file_path.stat().st_size > MAX_FILE_SIZE_BYTES:
            return 0, "too large"
    except OSError:
        return 0, "unreadable"

    try:
        git_sha = get_git_sha(repo_path, file_path)
    except (OSError, subprocess.SubprocessError):
        return 0, "unreadable"

    if not force:
        already = db.count_chunks_at_sha(conn, repo_id, rel_path, git_sha)
        if already:
            return already, None

    db.delete_chunks_for_file(conn, repo_id, rel_path)

    try:
        source = file_path.read_bytes()
        chunks = chunker.chunk_file(rel_path, git_sha=git_sha, source=source)
    except chunker.BinaryFileError:
        return 0, "binary"
    except chunker.UnsupportedLanguageError:
        return 0, "unsupported language"
    except (FileNotFoundError, PermissionError, OSError):
        return 0, "unreadable"

    db.upsert_chunks(conn, repo_id, chunks)
    return len(chunks), None


def ingest_repo(
    repo_path: str | Path,
    repo_name: str,
    repo_url: Optional[str] = None,
    on_file: Optional[Callable[[Path], None]] = None,
    force: bool = False,
) -> tuple[int, int, dict[str, int]]:
    """Chunk and persist a repo's source files, incrementally when possible.

    If the repo has been indexed before (repos.last_indexed_sha is set)
    and force=False, only files that changed/were added since that
    commit are re-chunked + re-upserted, and files that were deleted
    have their stored chunks removed. Otherwise every matching file in
    the repo is (re-)processed.

    Chunks are stored with repo-relative file paths. Calls
    on_file(file_path) after each file is processed, if given. Returns
    (repo_id, total_chunks_stored_or_updated, skipped_by_reason) —
    skipped_by_reason maps a short category (e.g. "unreadable",
    "unsupported language") to how many files hit it, so a run that
    silently touched 0 files is visible instead of looking identical to
    a real success. After a successful run, repos.last_indexed_sha is
    updated to the current HEAD (if any).
    """
    repo_path = Path(repo_path).resolve()
    conn = db.get_connection()
    try:
        repo_id = db.upsert_repo(conn, repo_name, repo_url)

        # Advisory lock scoped to this repo: without it, two concurrent
        # `sift index` runs on the same repo would interleave
        # delete_chunks_for_file/upsert_chunks calls against the same
        # rows -- not corrupting (upsert_chunks is idempotent per the
        # unique constraint), but racy and wasteful, and whichever
        # finishes last silently overwrites the other's
        # last_indexed_sha. Fail fast instead.
        if not db.try_advisory_lock(conn, repo_id):
            raise RepoLockedError(
                f"Repo '{repo_name}' is already being indexed by another sift process."
            )
        try:
            last_sha = None if force else db.get_last_indexed_sha(conn, repo_id)

            total_chunks = 0
            skipped: dict[str, int] = {}

            def _tally(skip_reason: Optional[str]) -> None:
                if skip_reason is not None:
                    skipped[skip_reason] = skipped.get(skip_reason, 0) + 1

            if last_sha is None:
                for file_path in walk_repo(repo_path):
                    rel_path = str(file_path.relative_to(repo_path))
                    chunks_stored, skip_reason = _process_file(
                        conn, repo_path, repo_id, rel_path, force=force
                    )
                    total_chunks += chunks_stored
                    _tally(skip_reason)
                    if on_file is not None:
                        on_file(file_path)
            else:
                changed_or_added, deleted = get_changed_or_deleted_files(repo_path, last_sha)

                for rel_path in deleted:
                    db.delete_chunks_for_file(conn, repo_id, rel_path)
                    if on_file is not None:
                        on_file(repo_path / rel_path)

                for rel_path in changed_or_added:
                    chunks_stored, skip_reason = _process_file(
                        conn, repo_path, repo_id, rel_path
                    )
                    total_chunks += chunks_stored
                    _tally(skip_reason)
                    if on_file is not None:
                        on_file(repo_path / rel_path)

            db.update_last_indexed_sha(conn, repo_id, get_head_sha(repo_path))

            return repo_id, total_chunks, skipped
        finally:
            db.advisory_unlock(conn, repo_id)
    finally:
        conn.close()
