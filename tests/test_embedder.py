"""Tests for sift.embedder's batching, login-state, and retry wiring —
no real NVIDIA API calls or real Postgres (db calls are mocked here;
real DB integration lives in test_db.py)."""

from __future__ import annotations

import httpx
import openai
import pytest

from sift import embedder, generator


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(generator, "CONFIG_PATH", tmp_path / "sift_config.json")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setattr(generator, "_client", None)
    monkeypatch.setattr(embedder, "_client", None)
    yield
    monkeypatch.setattr(embedder, "_client", None)


def _rate_limit_error() -> openai.RateLimitError:
    req = httpx.Request("POST", "https://example.com")
    resp = httpx.Response(429, request=req)
    return openai.RateLimitError("rate limited", response=resp, body=None)


def test_get_client_raises_when_not_logged_in():
    with pytest.raises(generator.NotLoggedInError):
        embedder._get_client()


def test_get_client_succeeds_once_key_is_set():
    generator.save_api_key("nvapi-test-key")
    client = embedder._get_client()
    assert client is not None
    assert embedder._get_client() is client


def test_save_api_key_resets_embedder_client_too():
    embedder._client = object()
    generator.save_api_key("nvapi-new")
    assert embedder._client is None


class _FakeEmbeddingItem:
    def __init__(self, vector: list[float]):
        self.embedding = vector


class _FakeEmbeddingResponse:
    def __init__(self, vectors: list[list[float]]):
        self.data = [_FakeEmbeddingItem(v) for v in vectors]


class _RecordingEmbeddings:
    def __init__(self):
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeEmbeddingResponse([[0.1, 0.2] for _ in kwargs["input"]])


class _FlakyEmbeddings:
    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise _rate_limit_error()
        return _FakeEmbeddingResponse([[0.1, 0.2] for _ in kwargs["input"]])


class _FakeClient:
    def __init__(self, embeddings):
        self.embeddings = embeddings


def test_embed_batch_splits_into_batch_size_chunks(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    recorder = _RecordingEmbeddings()
    monkeypatch.setattr(embedder, "_get_client", lambda: _FakeClient(recorder))

    texts = [f"text-{i}" for i in range(embedder.EMBED_BATCH_SIZE * 2 + 5)]
    result = embedder.embed_batch(texts, input_type="passage")

    assert len(result) == len(texts)
    assert len(recorder.calls) == 3  # 50 + 50 + 5
    assert len(recorder.calls[0]["input"]) == embedder.EMBED_BATCH_SIZE
    assert len(recorder.calls[2]["input"]) == 5
    for call in recorder.calls:
        assert call["extra_body"]["input_type"] == "passage"


def test_embed_batch_empty_input_makes_no_calls(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    recorder = _RecordingEmbeddings()
    monkeypatch.setattr(embedder, "_get_client", lambda: _FakeClient(recorder))

    assert embedder.embed_batch([], input_type="passage") == []
    assert recorder.calls == []


def test_embed_query_uses_query_input_type(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    recorder = _RecordingEmbeddings()
    monkeypatch.setattr(embedder, "_get_client", lambda: _FakeClient(recorder))

    vector = embedder.embed_query("what does this do")

    assert vector == [0.1, 0.2]
    assert recorder.calls[0]["extra_body"]["input_type"] == "query"
    assert recorder.calls[0]["input"] == ["what does this do"]


def test_embed_request_retries_on_rate_limit(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    flaky = _FlakyEmbeddings(fail_times=2)
    monkeypatch.setattr(embedder, "_get_client", lambda: _FakeClient(flaky))
    # tenacity's wait_random_exponential really sleeps between retries
    # (via time.sleep in tenacity/nap.py) -- skip the real wait.
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda seconds: None)

    result = embedder.embed_batch(["hello"], input_type="passage")

    assert result == [[0.1, 0.2]]
    assert flaky.calls == 3


def test_embed_chunks_writes_back_embeddings_for_pending_rows(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    recorder = _RecordingEmbeddings()
    monkeypatch.setattr(embedder, "_get_client", lambda: _FakeClient(recorder))

    pending_rows = [{"id": 1, "content": "foo"}, {"id": 2, "content": "bar"}]
    updates_written = []

    class _FakeConn:
        def close(self):
            pass

    monkeypatch.setattr(embedder.db, "get_connection", lambda: _FakeConn())
    monkeypatch.setattr(
        embedder.db, "get_chunks_missing_embedding", lambda conn, repo_id: pending_rows
    )
    monkeypatch.setattr(
        embedder.db,
        "update_chunk_embeddings",
        lambda conn, updates: updates_written.extend(updates),
    )

    batches_seen = []
    total = embedder.embed_chunks(repo_id=1, on_batch=lambda n: batches_seen.append(n))

    assert total == 2
    assert batches_seen == [2]
    assert [chunk_id for chunk_id, _ in updates_written] == [1, 2]


def test_embed_chunks_concurrent_covers_every_row_once(monkeypatch):
    """Many batches run concurrently; every pending row must be embedded
    and written back exactly once (order-independent)."""
    generator.save_api_key("nvapi-test-key")
    recorder = _RecordingEmbeddings()
    monkeypatch.setattr(embedder, "_get_client", lambda: _FakeClient(recorder))

    n = embedder.EMBED_BATCH_SIZE * 5 + 7  # 257 rows -> 6 batches
    pending_rows = [{"id": i, "content": f"c{i}"} for i in range(n)]
    updates_written = []
    write_lock = __import__("threading").Lock()

    class _FakeConn:
        def close(self):
            pass

    monkeypatch.setattr(embedder.db, "get_connection", lambda: _FakeConn())
    monkeypatch.setattr(
        embedder.db, "get_chunks_missing_embedding", lambda conn, repo_id: pending_rows
    )

    def _record(conn, updates):
        with write_lock:  # writes are serial in prod; guard the test list anyway
            updates_written.extend(updates)

    monkeypatch.setattr(embedder.db, "update_chunk_embeddings", _record)

    total = embedder.embed_chunks(repo_id=1)

    assert total == n
    assert sorted(cid for cid, _ in updates_written) == list(range(n))
