"""Embedding generation for sift.

Wraps calls to NVIDIA's NIM embeddings endpoint (OpenAI-compatible
client) to turn code chunks and queries into vectors for storage and
similarity search.

Model: nvidia/llama-nemotron-embed-1b-v2 (2048-dim) — the largest
verified-working NIM embedding model that still fits under pgvector's
4000-dim HNSW index cap for halfvec (nv-embed-v1 and nv-embedcode-7b-v1
are 4096-dim and exceed it; several other catalog entries 404 on this
account). This is an asymmetric query/passage model, so every request
must set `input_type` via `extra_body`: "passage" when embedding
chunks for indexing, "query" when embedding a search query. Same param
name is used across NVIDIA's NIM embedding models.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Literal, Optional

import openai
from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from sift import db
from sift.ratelimit import nvidia_rate_limiter

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
EMBEDDING_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
EMBEDDING_DIM = 2048
EMBED_BATCH_SIZE = 50
# Concurrent in-flight embedding requests. The shared nvidia_rate_limiter
# caps total throughput at 40 req/min regardless, so this only needs to be
# large enough to keep the cap saturated despite per-request latency; 8
# leaves headroom for slow requests. DB writes stay serial in the caller.
EMBED_CONCURRENCY = 8

_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        from sift.generator import NotLoggedInError, get_api_key

        api_key = get_api_key()
        if not api_key:
            raise NotLoggedInError(
                "No NVIDIA API key set. Run `sift login` or set NVIDIA_API_KEY."
            )
        # timeout so a hung connection fails (and tenacity retries) instead
        # of parking an embedding worker forever.
        _client = OpenAI(
            base_url=NVIDIA_BASE_URL, api_key=api_key, timeout=60.0, max_retries=0
        )
    return _client


@retry(
    retry=retry_if_exception_type(
        (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError)
    ),
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)
def _embed_request(batch: list[str], input_type: str) -> list[list[float]]:
    nvidia_rate_limiter.acquire()
    client = _get_client()
    response = client.embeddings.create(
        input=batch,
        model=EMBEDDING_MODEL,
        extra_body={"input_type": input_type, "truncate": "END"},
    )
    return [item.embedding for item in response.data]


def embed_batch(
    texts: list[str], input_type: Literal["query", "passage"]
) -> list[list[float]]:
    """Embed a list of texts, batched EMBED_BATCH_SIZE at a time.

    Retries with exponential backoff on rate limit errors.
    """
    if not texts:
        return []

    embeddings: list[list[float]] = []
    for offset in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[offset : offset + EMBED_BATCH_SIZE]
        embeddings.extend(_embed_request(batch, input_type))
    return embeddings


def embed_chunks(
    repo_id: int, on_batch: Optional[Callable[[int], None]] = None
) -> int:
    """Embed all chunks for repo_id that have no embedding yet.

    Fetches chunks with NULL embedding from the db, embeds their
    content with input_type="passage", and writes the vectors back in
    batches. Calls on_batch(n) after each batch is written, if given.
    Returns the total number of chunks embedded.
    """
    conn = db.get_connection()
    try:
        pending = db.get_chunks_missing_embedding(conn, repo_id)
        batches = [
            pending[offset : offset + EMBED_BATCH_SIZE]
            for offset in range(0, len(pending), EMBED_BATCH_SIZE)
        ]
        total = 0

        # API calls run concurrently (rate-limiter-gated); DB writes stay
        # serial here in the main thread since the connection isn't shared.
        with ThreadPoolExecutor(max_workers=EMBED_CONCURRENCY) as pool:
            futures = {
                pool.submit(
                    _embed_request,
                    [row["content"] for row in batch],
                    "passage",
                ): batch
                for batch in batches
            }
            for future in as_completed(futures):
                batch = futures[future]
                vectors = future.result()
                updates = [
                    (row["id"], vector) for row, vector in zip(batch, vectors)
                ]
                db.update_chunk_embeddings(conn, updates)

                total += len(batch)
                if on_batch is not None:
                    on_batch(len(batch))

        return total
    finally:
        conn.close()


def embed_query(query: str) -> list[float]:
    """Embed a single search query using input_type="query"."""
    return embed_batch([query], input_type="query")[0]
