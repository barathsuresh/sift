"""Answer generation for sift.

Takes retrieved code chunks plus the user query and calls NVIDIA's NIM
chat completions endpoint (OpenAI-compatible client) to produce a
grounded natural-language answer, citing file:line for every claim.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterator, Optional

import httpx
import openai
from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from sift.ratelimit import nvidia_rate_limiter

STREAM_MAX_RETRIES = 6

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
REQUEST_TIMEOUT_SECONDS = 180.0
# Omitting max_tokens (relying on each NIM model's own default) was
# tried and reverted: several models default to a very large ceiling,
# so a JSON-heavy multi-API answer would try to stream tens of
# thousands of tokens — looking "stuck" long before REQUEST_TIMEOUT
# even trips. 4000 comfortably covers a long structured answer
# (~15 APIs with sample JSON) without risking a runaway generation.
MAX_TOKENS = 4000
# Tried frequency_penalty (0.4, then 0.2) to stop a repetition-loop
# hallucination — reverted to 0. Valid JSON is made almost entirely of
# repeated `"` characters (every key/value wrapped in them); penalizing
# repeated tokens made smaller models (this was hit on
# meta/llama-3.1-8b-instruct) dodge the penalty by substituting
# unicode lookalike quotes ("„"/"""/"'"/"'") for the literal `"`,
# silently producing invalid JSON in every "sample JSON" block. Since
# MAX_TOKENS now bounds worst-case runaway length, and the system
# prompt below explicitly forbids inventing/looping endpoints, a
# frequency penalty isn't needed to prevent that failure mode anymore —
# and it actively broke a different, more important thing (valid JSON
# output) to guard against it.
FREQUENCY_PENALTY = 0.0

CONFIG_PATH = Path.home() / ".sift_config.json"
# 70B classic instruct (non-reasoning) fine-tune. Chosen over the 8b
# (looped/degenerated on vague prompts) and over reasoning models like
# nemotron-super / qwen3-next (they return content=None, spending the
# token budget on hidden reasoning_content the app never reads).
# llama-3.3-70b-instruct would also fit but currently hangs on NVIDIA's
# hosted endpoint. Slower than the 8b but streams, and stays coherent.
DEFAULT_CHAT_MODEL = "abacusai/dracarys-llama-3.1-70b-instruct"


def _read_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _write_config(data: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(data))
    CONFIG_PATH.chmod(0o600)


def _load_saved_chat_model() -> Optional[str]:
    return _read_config().get("chat_model")


def save_chat_model(model_id: str) -> None:
    """Persist model_id as the default chat model for future sessions."""
    data = _read_config()
    data["chat_model"] = model_id
    _write_config(data)


def _load_saved_api_key() -> Optional[str]:
    return _read_config().get("nvidia_api_key")


def _reset_clients() -> None:
    """Drop cached OpenAI clients in both generator and embedder, so a
    /login or /logout mid-session takes effect on the very next request
    instead of reusing a client authenticated with the old key."""
    global _client
    _client = None
    import sift.embedder as _embedder

    _embedder._client = None


def save_api_key(api_key: str) -> None:
    """Persist api_key to ~/.sift_config.json (mode 0600) and make it
    active for the current process immediately."""
    data = _read_config()
    data["nvidia_api_key"] = api_key
    _write_config(data)
    os.environ["NVIDIA_API_KEY"] = api_key
    _reset_clients()


def clear_api_key() -> None:
    """Remove any saved API key (logout)."""
    data = _read_config()
    data.pop("nvidia_api_key", None)
    _write_config(data)
    os.environ.pop("NVIDIA_API_KEY", None)
    _reset_clients()


def get_api_key() -> Optional[str]:
    """Resolve the active API key: env var takes precedence over the
    saved config, matching CHAT_MODEL's precedence rule."""
    return os.environ.get("NVIDIA_API_KEY") or _load_saved_api_key()


def is_logged_in() -> bool:
    return get_api_key() is not None


# Fall back to a saved key (from `sift login`) if NVIDIA_API_KEY isn't
# set in the environment/.env, so the CLI works across sessions
# without re-exporting it every time.
if not os.environ.get("NVIDIA_API_KEY"):
    _saved_key = _load_saved_api_key()
    if _saved_key:
        os.environ["NVIDIA_API_KEY"] = _saved_key


# Precedence: explicit NVIDIA_CHAT_MODEL env var > last model picked via
# /model (persisted to ~/.sift_config.json) > hardcoded default.
CHAT_MODEL = (
    os.environ.get("NVIDIA_CHAT_MODEL") or _load_saved_chat_model() or DEFAULT_CHAT_MODEL
)

SYSTEM_PROMPT = """You are a code assistant answering questions about a codebase using \
only the provided code excerpts as context.

Rules:
- Answer only using the excerpts given below. Do not use outside knowledge \
of libraries, frameworks, or common conventions to fill gaps.
- Every claim you make must cite the file:line range it came from, e.g. \
(sift/ingest.py:32-63).
- If asked to list APIs/endpoints/functions, list every one that actually \
appears in the excerpts, exactly once each — do not stop partway through \
even if the list is long or repetitive-looking. Never invent additional \
variants by recombining path segments, parameter names, or route patterns \
you weren't given verbatim — if it's not a distinct method+route/signature \
in the excerpts, it doesn't belong in the list. Once every real item from \
the excerpts is listed, stop; do not keep generating further "variations" \
of the same endpoint.
- If the excerpts don't contain enough information to answer the question, \
say exactly: "not found in indexed code" (you may still explain what the \
excerpts do cover, if partially relevant).
- Never abbreviate with "...", "// ...", "etc.", or "(similar for the rest)" \
in place of real content — every item in a list/JSON sample must be written \
out in full, even if it repeats a shape you already showed. Skipping items \
because they look similar is not allowed; if the full output is genuinely \
too long, cut the number of items instead of truncating any single one.
- Be concise and technical. Do not restate the excerpts verbatim; explain them.
"""

_client: Optional[OpenAI] = None


class NotLoggedInError(RuntimeError):
    pass


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = get_api_key()
        if not api_key:
            raise NotLoggedInError(
                "No NVIDIA API key set. Run `sift login` or set NVIDIA_API_KEY."
            )
        _client = OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=api_key,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    return _client


def list_models() -> list[str]:
    """Return all model ids from NVIDIA NIM's /v1/models catalog.

    This is the live source of truth for available models (no static
    list is maintained). The API doesn't distinguish chat vs.
    embedding/rerank/etc models in this response.
    """
    client = _get_client()
    return sorted(m.id for m in client.models.list())


# A single chunk should never dominate (let alone overflow) the model's
# context. Oversized chunks exist -- data/minified files the generic-text
# fallback windows by line count, so a 300KB JSON on a few long lines
# becomes one chunk. Truncate defensively here; ~24K chars (~6K tokens) is
# ample source for any real answer, and keeps min_k big chunks well under
# the model limit even before the token-budget cap counts them.
MAX_CONTEXT_CHARS_PER_CHUNK = 24000


def _format_context(chunks: list[dict]) -> str:
    blocks = []
    for chunk in chunks:
        label = f"{chunk['file_path']}:{chunk['start_line']}-{chunk['end_line']}"
        name_bits = " / ".join(
            b for b in (chunk.get("class_name"), chunk.get("function_name")) if b
        )
        header = f"### {label}" + (f" ({name_bits})" if name_bits else "")
        content = chunk["content"]
        if len(content) > MAX_CONTEXT_CHARS_PER_CHUNK:
            content = content[:MAX_CONTEXT_CHARS_PER_CHUNK] + "\n… [truncated]"
        blocks.append(f"{header}\n```{chunk.get('language', '')}\n{content}\n```")
    return "\n\n".join(blocks)


RETRYABLE_ERRORS = (
    openai.RateLimitError,
    openai.APIConnectionError,  # covers APITimeoutError too (subclass)
)


@retry(
    retry=retry_if_exception_type(RETRYABLE_ERRORS),
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)
def _chat_request(user_message: str) -> str:
    nvidia_rate_limiter.acquire()
    client = _get_client()
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=MAX_TOKENS,
        frequency_penalty=FREQUENCY_PENALTY,
    )
    return response.choices[0].message.content or "not found in indexed code"


def generate_answer(query: str, chunks: list[dict]) -> str:
    """Generate a grounded answer to query from the given retrieved chunks.

    Retries with exponential backoff on rate limit errors, and is
    proactively throttled (via sift.ratelimit) to stay under NVIDIA's
    40 requests/minute cap, shared with embedder.py.
    """
    if not chunks:
        return "not found in indexed code"

    context = _format_context(chunks)
    user_message = f"Question: {query}\n\nCode excerpts:\n\n{context}"
    return _chat_request(user_message)


REPETITION_LINE_LIMIT = 3
REPETITION_MIN_LEN = 24


def _stop_on_repetition(deltas: Iterator[str]) -> Iterator[str]:
    """Cut the stream when a small model degenerates into looping the
    same text forever (observed on meta/llama-3.1-8b-instruct: it
    repeated a paragraph until MAX_TOKENS). Stops on either failure
    shape: a single substantial line (>= REPETITION_MIN_LEN chars)
    emitted REPETITION_LINE_LIMIT times, OR a small cycle of distinct
    lines that keeps alternating (the model ping-ponging between 2-3
    sentences). Short/blank lines (bullets, punctuation) are ignored so
    legitimately repeated structure isn't clipped."""
    counts: dict[str, int] = {}
    pending = ""
    for delta in deltas:
        yield delta
        pending += delta
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            line = line.strip()
            if len(line) < REPETITION_MIN_LEN:
                continue
            counts[line] = counts.get(line, 0) + 1
            # single line looping, or a tight cycle where several lines
            # have each already recurred at least twice.
            if counts[line] >= REPETITION_LINE_LIMIT:
                return
            if sum(1 for c in counts.values() if c >= 2) >= 2:
                return


class NoAnswerError(RuntimeError):
    """The model finished (or kept timing out) without producing any
    answer text. Distinct from a transport error: the request itself
    'succeeded', but the chosen model gave nothing usable — an empty
    completion, or a reasoning-only model whose hidden reasoning_content
    this app doesn't stream, or a cold/slow endpoint that never emitted
    a single content token. Carries an actionable message so the REPL's
    error handler tells the user to switch models instead of showing a
    blank answer or a raw "read operation timed out"."""


def _no_answer_message(reason: str) -> str:
    return (
        f"Model '{CHAT_MODEL}' {reason} "
        f"Switch models with /model (e.g. {DEFAULT_CHAT_MODEL})."
    )


# Cap consecutive no-content read timeouts before giving up. A reasoning
# model that buffers its hidden reasoning never sends a content byte, so
# every attempt burns the full REQUEST_TIMEOUT_SECONDS. Without this cap
# it would loop the whole STREAM_MAX_RETRIES budget (minutes) before
# surfacing anything; two attempts is enough to rule out a transient
# cold start while failing fast on a model that will never answer.
MAX_NO_CONTENT_TIMEOUTS = 2


def _stream_chat_request(messages: list[dict]) -> Iterator[str]:
    """Yield content deltas from a streamed chat completion.

    Guarantees the caller never gets a silent blank or an opaque hang:
    - if the stream finishes with zero answer text (empty completion, or
      a reasoning-only model), raise NoAnswerError with an actionable
      message rather than yielding nothing;
    - a read timeout with nothing produced (cold/reasoning endpoint that
      never emits a token) is retried at most MAX_NO_CONTENT_TIMEOUTS
      times, then surfaced as NoAnswerError instead of looping the full
      retry budget for minutes;
    - once real content has already streamed, a mid-stream transport
      error stops cleanly instead of restarting from scratch (which
      would duplicate the answer already printed to the user).

    Rate limits and connection errors *before* any content is still
    retried from scratch with backoff, as before.
    """
    produced_content = False
    saw_reasoning = False
    timeout_attempts = 0

    for attempt in range(STREAM_MAX_RETRIES):
        nvidia_rate_limiter.acquire()
        client = _get_client()
        try:
            stream = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=0.2,
                max_tokens=MAX_TOKENS,
                frequency_penalty=FREQUENCY_PENALTY,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                # NIM reasoning models put their thinking here and leave
                # .content None the whole time — track it so an answer of
                # pure reasoning is reported as such, not as "no output".
                if getattr(delta, "reasoning_content", None):
                    saw_reasoning = True
                content = delta.content
                if content:
                    produced_content = True
                    yield content
            break
        # openai only wraps httpx errors into its own exception types at
        # request *initiation*. While *iterating* a stream, a stall reading
        # the SSE body surfaces as a raw httpx.ReadTimeout / TransportError,
        # unwrapped -- so both families must be caught here or a mid-stream
        # timeout escapes as the bare "read operation timed out" crash.
        # (httpx.TimeoutException is a subclass of httpx.TransportError, so
        # the timeout clause must come first.)
        except (openai.APITimeoutError, httpx.TimeoutException) as e:
            if produced_content:
                return  # already answered; don't restart and duplicate
            timeout_attempts += 1
            if timeout_attempts >= MAX_NO_CONTENT_TIMEOUTS:
                raise NoAnswerError(
                    _no_answer_message(
                        "timed out without producing any output — the endpoint "
                        "is slow/cold, or it's a reasoning-only model."
                    )
                ) from e
            time.sleep(min(60, 2**attempt))
        except (openai.RateLimitError, openai.APIConnectionError, httpx.TransportError) as e:
            if produced_content:
                return  # already answered; don't restart and duplicate
            if attempt == STREAM_MAX_RETRIES - 1:
                raise
            time.sleep(min(60, 2**attempt))

    if not produced_content:
        if saw_reasoning:
            raise NoAnswerError(
                _no_answer_message(
                    "returned only hidden reasoning and no answer text — it "
                    "looks like a reasoning model this app can't stream."
                )
            )
        raise NoAnswerError(_no_answer_message("returned no output."))


def generate_answer_stream(
    query: str, chunks: list[dict], history: Optional[list[dict]] = None
) -> Iterator[str]:
    """Stream a grounded answer to query, optionally continuing a
    multi-turn conversation via history (a list of prior
    {"role": "user"|"assistant", "content": str} turns).
    """
    if not chunks:
        yield "not found in indexed code"
        return

    context = _format_context(chunks)
    user_message = f"Question: {query}\n\nCode excerpts:\n\n{context}"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    yield from _stop_on_repetition(_stream_chat_request(messages))
