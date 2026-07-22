"""Retrieval logic for sift.

Given a query, searches the vector store (db.py) for relevant code
chunks via cosine similarity (vector_search), full-text + fuzzy symbol
match (keyword_search), or both merged with reciprocal rank fusion
(hybrid_search), before handing results to the generator.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
from typing import Optional

from sift import db, embedder

RRF_K = 60
DYNAMIC_MIN_K = 3
DYNAMIC_SCORE_FRACTION = 0.7

# No fixed max source count. Instead, cap by how many chunks fit in a
# context token budget — scales correctly whether chunks are tiny
# one-liners or huge functions, unlike a flat "top 15/30" guess. ~4
# chars/token is the standard rough estimate absent a real tokenizer
# (NIM's catalog spans many model families with different tokenizers,
# so an exact count isn't available without one more API round trip).
CONTEXT_TOKEN_BUDGET = 6000
CHARS_PER_TOKEN = 4

_RESULT_COLUMNS = """
    id,
    file_path,
    start_line,
    end_line,
    function_name,
    class_name,
    language,
    content
"""


def vector_search(query: str, repo_id: int, k: int = 20) -> list[dict]:
    """Embed query and return the top-k chunks for repo_id by cosine similarity.

    Uses input_type="query" (nvidia/nv-embedqa-e5-v5), matching the
    "passage" input_type used when chunks were embedded at index time.
    Each result includes a "score" in [-1, 1] (1 = identical), derived
    from pgvector's `<=>` cosine distance operator as 1 - distance.
    """
    query_vector = embedder.embed_query(query)
    query_literal = db.vector_literal(query_vector)

    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    {_RESULT_COLUMNS},
                    1 - (embedding <=> %s::halfvec) AS score
                FROM chunks
                WHERE repo_id = %s AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::halfvec
                LIMIT %s
                """,
                (query_literal, repo_id, query_literal, k),
            )
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]
    finally:
        conn.close()


# A symbol question ("where is the Bind function defined?") trigram-matched
# against the whole sentence scores ~0 -- similarity("Bind", the sentence) is
# tiny, so the real function never surfaces. Pull the one most symbol-like
# token so the trigram compares function_name against "Bind" (score 1.0),
# not the sentence. Returns None when nothing looks like an identifier, so
# keyword_search falls back to the raw query (no regression on prose queries).
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUERY_STOPWORDS = frozenset(
    "where what how does do is are the a an of in to this that which when why "
    "function method defined define call calls called use used using get set "
    "and or for it its return returns work works handle handles".split()
)


def _looks_like_symbol(token: str) -> bool:
    """Unambiguous code identifier: has an underscore (snake_case), an
    internal capital (CamelCase/mixedCase like DefaultBinder, syncPod), or
    is ALLCAPS (API, TTL)."""
    return (
        "_" in token
        or any(c.isupper() for c in token[1:])
        or (token.isupper() and len(token) >= 2)
    )


def _extract_symbol(query: str) -> Optional[str]:
    tokens = _IDENT.findall(query)
    code_like = [t for t in tokens if _looks_like_symbol(t)]
    if code_like:
        return max(code_like, key=len)
    # No obvious identifier -- a lone Capitalized word that isn't a
    # sentence-stopword is still likely the symbol ("... the Bind function").
    caps = [t for t in tokens if t[0].isupper() and len(t) >= 3 and t.lower() not in _QUERY_STOPWORDS]
    if caps:
        return max(caps, key=len)
    return None


def keyword_search(query: str, repo_id: int, k: int = 20) -> list[dict]:
    """Full-text + fuzzy symbol search for repo_id, ranked by relevance.

    Combines two signals against the indexes built in migrations/001_init.sql:
    - full-text search over chunks.content (GIN tsvector index)
    - trigram similarity of function_name against the symbol extracted
      from the query (falling back to the raw query when none is found),
      for fuzzy symbol matches (e.g. a typo'd or partial function name)

    Rows are deduped by chunk id, keeping the max score per signal, and
    ordered by (fts_score + trgm_score) desc.
    """
    symbol = _extract_symbol(query) or query
    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                WITH fts AS (
                    SELECT
                        {_RESULT_COLUMNS},
                        ts_rank(to_tsvector('english', content), plainto_tsquery('english', %s)) AS fts_score,
                        0.0::real AS trgm_score
                    FROM chunks
                    WHERE repo_id = %s
                        AND to_tsvector('english', content) @@ plainto_tsquery('english', %s)
                ),
                trgm AS (
                    SELECT
                        {_RESULT_COLUMNS},
                        0.0::real AS fts_score,
                        similarity(function_name, %s) AS trgm_score
                    FROM chunks
                    WHERE repo_id = %s
                        AND function_name IS NOT NULL
                        AND function_name %% %s
                ),
                combined AS (
                    SELECT * FROM fts
                    UNION ALL
                    SELECT * FROM trgm
                )
                SELECT
                    id, file_path, start_line, end_line, function_name,
                    class_name, language, content,
                    max(fts_score) AS fts_score,
                    max(trgm_score) AS trgm_score
                FROM combined
                GROUP BY id, file_path, start_line, end_line, function_name,
                    class_name, language, content
                ORDER BY (max(fts_score) + max(trgm_score)) DESC
                LIMIT %s
                """,
                (query, repo_id, query, symbol, repo_id, symbol, k),
            )
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]
    finally:
        conn.close()


# Generated code and test files match symbol queries too (they name the
# same functions), and routinely outrank the real implementation. Demote
# them in the fused ranking so impl wins when both match, without hiding
# them entirely -- a query that only lives in a test still surfaces it.
_GENERATED_MARKERS = ("zz_generated", ".pb.go", ".pb.gw.go", "_openapi.json", "generated.pb")
_DEMOTE_TEST = 0.5
_DEMOTE_GENERATED = 0.35


def _demotion(file_path: str) -> float:
    if os.environ.get("SIFT_NO_DEMOTE"):
        return 1.0
    fp = file_path.lower()
    if any(m in fp for m in _GENERATED_MARKERS):
        return _DEMOTE_GENERATED
    if fp.endswith("_test.go") or "_test." in fp or fp.endswith(".spec.ts") or "/test/" in fp:
        return _DEMOTE_TEST
    return 1.0


def _reciprocal_rank_fusion(
    result_lists: list[list[dict]], rrf_k: int = RRF_K
) -> list[dict]:
    """Merge ranked result lists via RRF. Returns ALL merged candidates,
    sorted best-first — callers decide how many to keep."""
    scores: dict[int, float] = {}
    chunks_by_id: dict[int, dict] = {}

    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            chunk_id = chunk["id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunks_by_id.setdefault(chunk_id, chunk)

    for chunk_id, chunk in chunks_by_id.items():
        scores[chunk_id] *= _demotion(chunk.get("file_path") or "")

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)

    merged = []
    for chunk_id in ranked_ids:
        chunk = dict(chunks_by_id[chunk_id])
        chunk["rrf_score"] = scores[chunk_id]
        merged.append(chunk)
    return merged


def _dynamic_k_from_vector_scores(
    vector_results: list[dict],
    min_k: int = DYNAMIC_MIN_K,
    score_fraction: float = DYNAMIC_SCORE_FRACTION,
) -> int:
    """Decide how many results are *relevant enough* to keep, based on
    vector_search's raw cosine scores rather than the RRF-fused score.
    No upper clamp here — relevance alone decides; _cap_by_token_budget
    is what keeps the final count sane for the model's context.

    RRF's 1/(rrf_k + rank) decay is deliberately smooth (that's what
    makes it good at blending two rankings) — it never falls off a
    real cliff, so a percentage-of-top threshold on rrf_score just
    always hits the same count regardless of query specificity
    (verified: gave a *narrower* result set for a broad query than a
    narrow one). Cosine similarity has genuine semantic magnitude, so a
    relative threshold on it actually distinguishes a tight, specific
    match (score drops fast) from a vague query (many chunks stay close
    to the top score).
    """
    if not vector_results:
        return min_k

    top_score = vector_results[0]["score"]
    if top_score <= 0:
        return min_k

    threshold = top_score * score_fraction
    count = sum(1 for r in vector_results if r["score"] >= threshold)
    return max(min_k, count)


def _cap_by_token_budget(
    chunks: list[dict],
    min_k: int = DYNAMIC_MIN_K,
    budget: int = CONTEXT_TOKEN_BUDGET,
) -> int:
    """How many of chunks (already sorted best-first) fit under the
    context token budget, always keeping at least min_k regardless of
    size — a single huge chunk still gets through rather than dropping
    to zero sources."""
    total_tokens = 0
    count = 0
    for chunk in chunks:
        tokens = max(1, len(chunk["content"]) // CHARS_PER_TOKEN)
        if count >= min_k and total_tokens + tokens > budget:
            break
        total_tokens += tokens
        count += 1
    return count


def hybrid_search(
    query: str, repo_id: int, k: Optional[int] = None, pool_size: int = 40
) -> list[dict]:
    """Run vector_search and keyword_search in parallel and merge via RRF.

    Each underlying search pulls pool_size candidates. If k is given,
    returns exactly the top k merged (RRF-ranked) results. If k is None
    (default), the RRF ranking/order is kept but how many to return is
    decided in two stages: _dynamic_k_from_vector_scores picks how many
    are relevant enough (no fixed ceiling), then _cap_by_token_budget
    trims that down to whatever fits the context token budget — so a
    handful of huge functions and a page of one-liners both end up
    sized correctly, instead of both being clipped to the same count.
    """
    if not query.strip():
        # vector_search embeds the query, and the embedding API rejects an
        # empty/whitespace input with a raw 400 -- surface a clean error at
        # the shared entry point instead (both REPL and CLI already guard,
        # this covers any other caller / a whitespace-only slip-through).
        raise ValueError("query cannot be empty")

    if k is not None and k < 1:
        # merged[:k] with a negative k silently slices from the *end*
        # (Python list semantics), returning nearly the whole pool
        # instead of erroring -- k=0 would silently return zero sources
        # with no explanation either. Both are caller mistakes, not
        # valid inputs.
        raise ValueError(f"k must be a positive integer, got {k}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        vector_future = executor.submit(vector_search, query, repo_id, pool_size)
        keyword_future = executor.submit(keyword_search, query, repo_id, pool_size)
        vector_results = vector_future.result()
        keyword_results = keyword_future.result()

    merged = _reciprocal_rank_fusion([vector_results, keyword_results])

    if k is not None:
        return merged[:k]

    relevant_k = _dynamic_k_from_vector_scores(vector_results)
    candidates = merged[:relevant_k]
    budget_k = _cap_by_token_budget(candidates)
    return candidates[:budget_k]
