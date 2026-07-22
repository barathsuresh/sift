"""Tests for sift.generator's config persistence, login state, and
retry wiring — no real NVIDIA API calls. The chat client is mocked;
retries are driven by real tenacity logic against a fake client so the
actual retry/backoff wiring is what's under test, not a mock of it.
"""

from __future__ import annotations

import httpx
import openai
import pytest

from sift import generator


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Every test gets its own ~/.sift_config.json equivalent and a
    clean env/client cache, so nothing here can touch the real config
    file or leak state between tests."""
    monkeypatch.setattr(generator, "CONFIG_PATH", tmp_path / "sift_config.json")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setattr(generator, "_client", None)
    yield
    monkeypatch.setattr(generator, "_client", None)


def _rate_limit_error() -> openai.RateLimitError:
    req = httpx.Request("POST", "https://example.com")
    resp = httpx.Response(429, request=req)
    return openai.RateLimitError("rate limited", response=resp, body=None)


def _connection_error() -> openai.APIConnectionError:
    req = httpx.Request("POST", "https://example.com")
    return openai.APIConnectionError(request=req)


def test_save_and_load_api_key_roundtrip():
    generator.save_api_key("nvapi-test-key")
    assert generator._load_saved_api_key() == "nvapi-test-key"
    assert generator.get_api_key() == "nvapi-test-key"
    assert generator.is_logged_in() is True


def test_clear_api_key_removes_it():
    generator.save_api_key("nvapi-test-key")
    generator.clear_api_key()
    assert generator._load_saved_api_key() is None
    assert generator.get_api_key() is None
    assert generator.is_logged_in() is False


def test_env_var_takes_precedence_over_saved_key(monkeypatch):
    generator.save_api_key("nvapi-saved")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-from-env")
    assert generator.get_api_key() == "nvapi-from-env"


def test_save_api_key_resets_cached_clients(monkeypatch):
    generator._client = object()
    import sift.embedder as embedder

    embedder._client = object()

    generator.save_api_key("nvapi-new")

    assert generator._client is None
    assert embedder._client is None


def test_get_client_raises_when_not_logged_in():
    assert generator.get_api_key() is None
    with pytest.raises(generator.NotLoggedInError):
        generator._get_client()


def test_get_client_succeeds_once_key_is_set():
    generator.save_api_key("nvapi-test-key")
    client = generator._get_client()
    assert client is not None
    # cached: second call returns the same instance
    assert generator._get_client() is client


def test_save_chat_model_roundtrip():
    generator.save_chat_model("some/other-model")
    assert generator._load_saved_chat_model() == "some/other-model"


class _FakeChoice:
    def __init__(self, content: str):
        self.message = type("Msg", (), {"content": content})()


class _FakeResponse:
    def __init__(self, content: str):
        self.choices = [_FakeChoice(content)]


class _FlakyCompletions:
    """Fails with a retryable error `fail_times` times, then succeeds."""

    def __init__(self, fail_times: int, error_factory=_rate_limit_error):
        self.fail_times = fail_times
        self.error_factory = error_factory
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error_factory()
        return _FakeResponse("the answer")


class _FakeClient:
    def __init__(self, completions):
        self.chat = type("Chat", (), {"completions": completions})()


def test_chat_request_retries_on_rate_limit_then_succeeds(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    fake_completions = _FlakyCompletions(fail_times=2)
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake_completions))
    # tenacity's wait_random_exponential really sleeps between retries;
    # skip the real wait so the test runs instantly.
    monkeypatch.setattr(generator.time, "sleep", lambda seconds: None)

    result = generator._chat_request("hello")

    assert result == "the answer"
    assert fake_completions.calls == 3


def test_chat_request_retries_on_connection_error(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    fake_completions = _FlakyCompletions(fail_times=1, error_factory=_connection_error)
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake_completions))
    monkeypatch.setattr(generator.time, "sleep", lambda seconds: None)

    result = generator._chat_request("hello")

    assert result == "the answer"
    assert fake_completions.calls == 2


def test_chat_request_gives_up_after_max_attempts(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    # Always fails -- more than STOP_AFTER_ATTEMPT(6) worth of failures
    fake_completions = _FlakyCompletions(fail_times=999)
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake_completions))
    monkeypatch.setattr(generator.time, "sleep", lambda seconds: None)

    with pytest.raises(openai.RateLimitError):
        generator._chat_request("hello")

    assert fake_completions.calls == 6


def test_chat_request_does_not_retry_non_retryable_errors(monkeypatch):
    generator.save_api_key("nvapi-test-key")

    class _AlwaysBadRequest:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            req = httpx.Request("POST", "https://example.com")
            resp = httpx.Response(400, request=req)
            raise openai.BadRequestError("bad request", response=resp, body=None)

    fake_completions = _AlwaysBadRequest()
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake_completions))

    with pytest.raises(openai.BadRequestError):
        generator._chat_request("hello")

    assert fake_completions.calls == 1  # no retry attempted


def test_generate_answer_returns_placeholder_for_no_chunks():
    assert generator.generate_answer("q", []) == "not found in indexed code"


def test_format_context_includes_file_and_lines():
    chunks = [
        {
            "file_path": "a.py",
            "start_line": 1,
            "end_line": 5,
            "class_name": None,
            "function_name": "foo",
            "language": "python",
            "content": "def foo(): pass",
        }
    ]
    context = generator._format_context(chunks)
    assert "a.py:1-5" in context
    assert "foo" in context
    assert "def foo(): pass" in context


class _Delta:
    def __init__(self, content=None, reasoning_content=None):
        self.content = content
        if reasoning_content is not None:
            self.reasoning_content = reasoning_content


class _StreamChunk:
    def __init__(self, delta):
        self.choices = [type("Choice", (), {"delta": delta})()]


class _StreamCompletions:
    """Streaming fake: create() returns an iterator of chunks, or raises
    part-way through if `raise_after` is set (to simulate a mid-stream
    transport failure)."""

    def __init__(self, chunks, raise_after=None, error_factory=None):
        self.chunks = chunks
        self.raise_after = raise_after
        self.error_factory = error_factory
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1

        def gen():
            for i, chunk in enumerate(self.chunks):
                if self.raise_after is not None and i == self.raise_after:
                    raise self.error_factory()
                yield chunk

        return gen()


def _no_rate_limit(monkeypatch):
    monkeypatch.setattr(generator.nvidia_rate_limiter, "acquire", lambda: None)
    monkeypatch.setattr(generator.time, "sleep", lambda s: None)


def _timeout_error():
    req = httpx.Request("POST", "https://example.com")
    return openai.APITimeoutError(request=req)


def _httpx_read_timeout():
    # the RAW exception a mid-stream stall actually raises: openai does not
    # wrap httpx errors while iterating the SSE body, only at request start.
    return httpx.ReadTimeout("The read operation timed out")


def test_stream_yields_content_deltas(monkeypatch):
    generator.save_api_key("nvapi-test-key")
    _no_rate_limit(monkeypatch)
    chunks = [_StreamChunk(_Delta(content="hello ")), _StreamChunk(_Delta(content="world"))]
    fake = _StreamCompletions(chunks)
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake))

    assert "".join(generator._stream_chat_request([])) == "hello world"


def test_stream_raises_no_answer_on_empty_completion(monkeypatch):
    # every delta has content=None (maverick's observed blank output):
    # must raise a clear NoAnswerError, never yield an empty stream.
    generator.save_api_key("nvapi-test-key")
    _no_rate_limit(monkeypatch)
    chunks = [_StreamChunk(_Delta(content=None)), _StreamChunk(_Delta(content=None))]
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(_StreamCompletions(chunks)))

    with pytest.raises(generator.NoAnswerError) as exc:
        list(generator._stream_chat_request([]))
    assert "no output" in str(exc.value)


def test_stream_reports_reasoning_only_model(monkeypatch):
    # a reasoning model streams reasoning_content but never .content:
    # the message must call that out (so the user picks an instruct model).
    generator.save_api_key("nvapi-test-key")
    _no_rate_limit(monkeypatch)
    chunks = [_StreamChunk(_Delta(reasoning_content="thinking...")) for _ in range(3)]
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(_StreamCompletions(chunks)))

    with pytest.raises(generator.NoAnswerError) as exc:
        list(generator._stream_chat_request([]))
    assert "reasoning" in str(exc.value).lower()


def test_stream_gives_up_after_repeated_no_content_timeouts(monkeypatch):
    # a reasoning/cold endpoint that never emits a token must fail fast
    # (bounded timeout attempts), not loop the whole retry budget.
    generator.save_api_key("nvapi-test-key")
    _no_rate_limit(monkeypatch)
    fake = _StreamCompletions([None], raise_after=0, error_factory=_timeout_error)
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake))

    with pytest.raises(generator.NoAnswerError):
        list(generator._stream_chat_request([]))
    assert fake.calls == generator.MAX_NO_CONTENT_TIMEOUTS


def test_stream_handles_raw_httpx_read_timeout(monkeypatch):
    # regression: a mid-stream stall raises a RAW httpx.ReadTimeout (openai
    # doesn't wrap it during SSE iteration). It must be caught and bounded
    # to NoAnswerError, never escape as the bare "read operation timed out".
    generator.save_api_key("nvapi-test-key")
    _no_rate_limit(monkeypatch)
    fake = _StreamCompletions([None], raise_after=0, error_factory=_httpx_read_timeout)
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake))

    with pytest.raises(generator.NoAnswerError):
        list(generator._stream_chat_request([]))
    assert fake.calls == generator.MAX_NO_CONTENT_TIMEOUTS


def test_stream_httpx_timeout_after_content_stops_clean(monkeypatch):
    # raw httpx timeout AFTER text streamed: keep what we have, don't restart.
    generator.save_api_key("nvapi-test-key")
    _no_rate_limit(monkeypatch)
    chunks = [_StreamChunk(_Delta(content="partial")), None]
    fake = _StreamCompletions(chunks, raise_after=1, error_factory=_httpx_read_timeout)
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake))

    assert "".join(generator._stream_chat_request([])) == "partial"
    assert fake.calls == 1


def test_stream_does_not_restart_after_content_then_error(monkeypatch):
    # content already streamed, then a mid-stream timeout: must stop
    # cleanly with what it has, NOT restart (which would duplicate text).
    generator.save_api_key("nvapi-test-key")
    _no_rate_limit(monkeypatch)
    chunks = [_StreamChunk(_Delta(content="partial")), None]  # None triggers raise_after
    fake = _StreamCompletions(chunks, raise_after=1, error_factory=_timeout_error)
    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient(fake))

    assert "".join(generator._stream_chat_request([])) == "partial"
    assert fake.calls == 1  # no restart


def test_format_context_truncates_oversized_chunk():
    # a single giant chunk (e.g. a 300KB data file the generic-text
    # fallback windowed by line, not size) must not blow the model context.
    big = "x" * (generator.MAX_CONTEXT_CHARS_PER_CHUNK * 3)
    chunks = [
        {
            "file_path": "data.json",
            "start_line": 1,
            "end_line": 2,
            "class_name": None,
            "function_name": None,
            "language": "text",
            "content": big,
        }
    ]
    context = generator._format_context(chunks)
    assert "[truncated]" in context
    assert len(context) < generator.MAX_CONTEXT_CHARS_PER_CHUNK + 200
