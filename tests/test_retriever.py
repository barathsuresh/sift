"""Tests for the pure/no-DB parts of sift.retriever: RRF fusion and the
two-stage dynamic result-count cutoff."""

from __future__ import annotations

from sift.retriever import (
    CHARS_PER_TOKEN,
    CONTEXT_TOKEN_BUDGET,
    DYNAMIC_MIN_K,
    _cap_by_token_budget,
    _dynamic_k_from_vector_scores,
    _reciprocal_rank_fusion,
)


def _chunk(chunk_id: int, **overrides) -> dict:
    base = {"id": chunk_id, "content": "x" * 40}
    base.update(overrides)
    return base


def test_rrf_favors_items_ranked_high_in_both_lists():
    list_a = [_chunk(1), _chunk(2), _chunk(3)]
    list_b = [_chunk(2), _chunk(3), _chunk(1)]
    merged = _reciprocal_rank_fusion([list_a, list_b])
    # id=2 is rank 2 in A and rank 1 in B -> best combined score
    assert merged[0]["id"] == 2


def test_rrf_dedupes_by_id_keeping_best_score():
    list_a = [_chunk(1), _chunk(2)]
    list_b = [_chunk(1)]
    merged = _reciprocal_rank_fusion([list_a, list_b])
    ids = [c["id"] for c in merged]
    assert ids.count(1) == 1
    assert set(ids) == {1, 2}


def test_rrf_empty_lists():
    assert _reciprocal_rank_fusion([[], []]) == []


def test_dynamic_k_tight_query_keeps_few():
    # scores drop off a cliff after the top 4 -> only those qualify
    # (well above DYNAMIC_MIN_K, so the floor isn't what's under test)
    vector_results = [
        {"score": 0.9},
        {"score": 0.88},
        {"score": 0.85},
        {"score": 0.82},
        {"score": 0.3},
        {"score": 0.2},
    ]
    assert _dynamic_k_from_vector_scores(vector_results) == 4


def test_dynamic_k_respects_min_k_floor_even_when_scores_all_drop_off():
    # only 1 result clears the threshold, but DYNAMIC_MIN_K=3 still wins
    vector_results = [{"score": 0.9}, {"score": 0.3}, {"score": 0.2}, {"score": 0.1}]
    assert _dynamic_k_from_vector_scores(vector_results) == DYNAMIC_MIN_K


def test_dynamic_k_broad_query_keeps_many():
    # scores stay close to the top across many results -> no upper clamp
    vector_results = [{"score": 0.9 - i * 0.01} for i in range(25)]
    assert _dynamic_k_from_vector_scores(vector_results) == 25


def test_dynamic_k_empty_results_returns_floor():
    assert _dynamic_k_from_vector_scores([]) == DYNAMIC_MIN_K


def test_dynamic_k_zero_top_score_returns_floor():
    assert _dynamic_k_from_vector_scores([{"score": 0.0}, {"score": 0.0}]) == DYNAMIC_MIN_K


def test_token_budget_caps_large_chunks():
    # each chunk ~ (5000 // CHARS_PER_TOKEN) tokens; budget should cut well before all 10
    big_chunks = [_chunk(i, content="x" * 5000) for i in range(10)]
    kept = _cap_by_token_budget(big_chunks)
    tokens_per_chunk = 5000 // CHARS_PER_TOKEN
    assert kept < 10
    assert kept * tokens_per_chunk <= CONTEXT_TOKEN_BUDGET or kept == DYNAMIC_MIN_K


def test_token_budget_keeps_all_small_chunks():
    small_chunks = [_chunk(i, content="x" * 40) for i in range(10)]
    assert _cap_by_token_budget(small_chunks) == 10


def test_token_budget_never_drops_below_min_k():
    # a single enormous chunk still must not reduce count below min_k
    huge_chunks = [_chunk(i, content="x" * 100_000) for i in range(DYNAMIC_MIN_K + 2)]
    assert _cap_by_token_budget(huge_chunks) >= DYNAMIC_MIN_K
