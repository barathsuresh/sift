"""Sanity check: re-embed a stored chunk's own content (same input_type
as stored: "passage") and confirm it matches its stored embedding
(cosine similarity > 0.99). This checks pipeline determinism, not
query/passage alignment.

nv-embedqa-e5-v5 is an asymmetric model: query and passage embeddings
of identical text are NOT expected to be near-identical (they live in
different subspaces by design), so this check re-embeds as "passage"
to match what was stored, rather than as "query".

Usage:
    python scripts/sanity_check_embeddings.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

load_dotenv()

from sift import db, embedder  # noqa: E402


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


def main() -> None:
    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content, embedding
                FROM chunks
                WHERE embedding IS NOT NULL
                LIMIT 1
                """
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if row is None:
        print("No embedded chunks found. Run `sift index <repo_path>` first.")
        sys.exit(1)

    chunk_id, content, stored_embedding = row
    if isinstance(stored_embedding, str):
        stored_embedding = [float(v) for v in stored_embedding.strip("[]").split(",")]
    else:
        stored_embedding = list(stored_embedding)

    fresh_embedding = embedder.embed_batch([content], input_type="passage")[0]

    similarity = cosine_similarity(stored_embedding, fresh_embedding)
    print(f"Chunk id: {chunk_id}")
    print(f"Cosine similarity (stored vs re-embedded, both input_type=passage): {similarity:.6f}")

    if similarity > 0.99:
        print("PASS")
    else:
        print("FAIL")
        sys.exit(1)


if __name__ == "__main__":
    main()
