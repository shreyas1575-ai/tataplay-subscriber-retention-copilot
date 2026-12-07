"""llm_client.py -- one reliable entry point for chat-completion calls.

Default (offline): every call goes to the supplied mock_llm.post, no key, no network, no cost.
Live mode (optional, never used for grading): set LLM_MODE=live and LLM_API_KEY=<your key> in the
environment (for example from a git-ignored .env file); LLM_URL may override the endpoint. The same
call_llm function then uses requests.post against the real OpenRouter-style URL. No key is stored in code."""
import os
import time

import common  # noqa: F401  (puts the repository root on sys.path so mock_llm imports)
import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05                     # seconds; waits are BASE_DELAY * 2**n before retry n (n = 0, 1, 2)
MAX_RETRIES = 3                       # retries on 429 only
STATS = {"posts": 0, "rate_limited": 0, "length_truncations": 0}


class LLMError(RuntimeError):
    """Raised for a non-retryable HTTP status (400, 401, 404, ...) or when 429 retries are exhausted."""

    def __init__(self, status_code, message):
        super().__init__(f"LLM request failed with HTTP {status_code}: {message}")
        self.status_code = status_code


def reset_stats():
    """Zero the per-run counters (posts made, rate limits recovered, length truncations)."""
    for k in STATS:
        STATS[k] = 0


def _live():
    """True when LLM_MODE=live is set in the environment."""
    return os.environ.get("LLM_MODE", "mock").lower() == "live"


def _endpoint():
    """Return (url, post_function, api_key) for the active mode."""
    if _live():
        import requests                                            # only needed for the optional live mode
        key = os.environ.get("LLM_API_KEY")
        if not key:
            raise LLMError(401, "LLM_MODE=live but LLM_API_KEY is not set in the environment")
        return os.environ.get("LLM_URL", mock_llm.URL), requests.post, key
    return mock_llm.URL, mock_llm.post, os.environ.get("LLM_API_KEY", "offline-mock")


def build_headers(api_key):
    """Authorization: Bearer <key> and Content-Type headers."""
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def build_payload(messages, temperature=0.0, max_tokens=300):
    """Request body: model, messages, temperature, max_tokens."""
    return {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}


def call_llm_full(messages, temperature=0.0, max_tokens=300, url=None, headers=None):
    """Send one chat request and return {"text", "finish_reason", "status_code", "attempts"}.

    Retries only on 429 (at most MAX_RETRIES times, waiting BASE_DELAY * 2**n before retry n).
    Raises LLMError immediately (no retry) for 400, 401, 404 or any other non-200 status.
    `url` and `headers` exist only so the error demonstrations can send a wrong URL or no auth header."""
    default_url, post, key = _endpoint()
    url = url or default_url
    headers = build_headers(key) if headers is None else headers
    payload = build_payload(messages, temperature, max_tokens)
    for attempt in range(MAX_RETRIES + 1):
        STATS["posts"] += 1
        resp = post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            finish = choice.get("finish_reason")
            if finish == "length":
                STATS["length_truncations"] += 1
                print(f"  [llm_client] note: finish_reason='length' -- reply was cut at max_tokens={max_tokens}")
            return {"text": choice["message"]["content"], "finish_reason": finish, "status_code": 200, "attempts": attempt + 1}
        if resp.status_code == 429:
            if attempt == MAX_RETRIES:
                raise LLMError(429, f"rate limited after {MAX_RETRIES} retries")
            STATS["rate_limited"] += 1
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        try:
            msg = resp.json().get("error", {}).get("message", resp.text)
        except Exception:                                               # pragma: no cover - non-JSON error body
            msg = getattr(resp, "text", "")
        raise LLMError(resp.status_code, msg)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send messages (list of {"role", "content"}) and return the reply text (only on HTTP 200)."""
    return call_llm_full(messages, temperature, max_tokens)["text"]


ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}


def prompt_value_to_messages(prompt_value):
    """Convert a LangChain prompt value (or list of messages) into the API's list of role/content dicts."""
    msgs = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else prompt_value
    return [{"role": ROLE_MAP[m.type], "content": m.content} for m in msgs]


def llm_from_prompt(prompt_value):
    """Plain function for LangChain pipes: prompt value in, reply text out (prompt | llm_from_prompt | parser)."""
    return call_llm(prompt_value_to_messages(prompt_value))
