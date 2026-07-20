"""Dump chunker output for a repo to chunks_debug.json for manual inspection.

Usage:
    python scripts/dump_chunks.py /path/to/test/repo
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning, module="tree_sitter")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sift import chunker, ingest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_path", help="Path to the repo to chunk")
    parser.add_argument(
        "-o",
        "--output",
        default="chunks_debug.json",
        help="Output JSON file (default: chunks_debug.json)",
    )
    args = parser.parse_args()

    repo_path = Path(args.repo_path).resolve()
    all_chunks = []
    errors = []

    for file_path in ingest.walk_repo(repo_path):
        try:
            git_sha = ingest.get_git_sha(repo_path, file_path)
        except Exception:
            git_sha = None
        try:
            chunks = chunker.chunk_file(file_path, git_sha=git_sha)
        except chunker.UnsupportedLanguageError:
            continue
        except Exception as exc:
            errors.append({"file": str(file_path), "error": str(exc)})
            continue
        all_chunks.extend(chunks)

    output_path = Path(args.output)
    output_path.write_text(json.dumps(all_chunks, indent=2))

    print(f"Wrote {len(all_chunks)} chunks from repo {repo_path} to {output_path}")
    if errors:
        print(f"{len(errors)} file(s) failed to chunk:")
        for e in errors:
            print(f"  {e['file']}: {e['error']}")


if __name__ == "__main__":
    main()
