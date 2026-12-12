"""Judge providers. Keys are read only from environment variables and never stored.

judge(prompt) -> str         Gemini (generates text)
jev_choice(state, ...)       Jev / TypeSafe (typed Choice question with probabilities)
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .config import Config

KEY_VARS = {"gemini": "GEMINI_API_KEY", "jev": "TYPESAFE_API_KEY"}


class ProviderError(Exception):
    """kind: 'rate_limit' | 'transient' | 'auth' | 'too_long' | 'other'."""

    def __init__(self, kind: str, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


def has_key(provider: str) -> bool:
    return bool(os.environ.get(KEY_VARS[provider]))


def _kind_for_status(status: int | None) -> str:
    if status == 429:
        return "rate_limit"
    if status in (401, 403, 404):
        return "auth"  # wrong key, no access, or unknown model: stop the run
    if status is None or status >= 500 or status == 408:
        return "transient"
    return "other"


# ---------------------------------------------------------------- Gemini

_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["A", "B", "tie", "review"]}},
    "required": ["verdict"],
}
_CLIENT = None


def _gemini_client(config: Config):
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        from google.genai import types

        _CLIENT = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            # attempts=1: no hidden SDK retries, so judge_run.py alone controls
            # backoff and the requests-per-minute budget.
            http_options=types.HttpOptions(timeout=int(config.request_timeout_seconds * 1000),
                                           retry_options=types.HttpRetryOptions(attempts=1)),
        )
    return _CLIENT


def judge(prompt: str, config: Config = Config()) -> str:
    """One fresh, stateless call to Gemini. Returns the raw output text.

    No temperature is sent: current Gemini models ignore it.
    """
    try:
        interaction = _gemini_client(config).interactions.create(
            model=config.gemini_model,
            input=prompt,
            store=False,  # no server-side history between calls
            generation_config={"max_output_tokens": config.judge_max_output_tokens},
            response_format={"type": "text", "mime_type": "application/json",
                             "schema": _VERDICT_SCHEMA},
        )
    except Exception as exc:
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        status = status if isinstance(status, int) else None
        raise ProviderError(_kind_for_status(status), f"{type(exc).__name__} status={status} {exc}")
    if interaction.status != "completed":
        # e.g. "incomplete" when the output token limit was reached
        raise ProviderError("other", f"interaction status={interaction.status}: not accepted")
    return interaction.output_text or ""


# ---------------------------------------------------------------- Jev

def jev_choice(state: dict, instructions: str, config: Config) -> dict:
    """Choice question over A / B / tie. Returns the parsed API response."""
    body = {
        "model": config.jev_model,
        "state": state,
        "questions": {"verdict": {
            "type": "choice",
            "instructions": instructions,
            "criteria": {"A": "Translation A is better.", "B": "Translation B is better.",
                         "tie": "The two translations are equally good or equally bad."},
        }},
    }
    request = urllib.request.Request(
        config.jev_url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {os.environ['TYPESAFE_API_KEY']}",
                 "Content-Type": "application/json", "User-Agent": "p4-eval/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.request_timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        if exc.code == 400 and "max_tokens_exceeded" in detail:
            raise ProviderError("too_long", detail)
        retry_after = exc.headers.get("retry-after") if exc.headers else None
        kind = "transient" if exc.code == 529 else _kind_for_status(exc.code)
        raise ProviderError(kind, f"HTTP {exc.code} {detail}",
                            float(retry_after) if retry_after and retry_after.isdigit() else None)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ProviderError("transient", f"{type(exc).__name__} {exc}")


def parse_jev(response: dict) -> dict[str, float]:
    """The full probability vector, strictly checked."""
    probabilities = response["answers"]["verdict"]["probabilities"]
    if set(probabilities) != {"A", "B", "tie"}:
        raise ValueError(f"unexpected probability labels: {sorted(probabilities)}")
    return {label: float(probabilities[label]) for label in ("A", "B", "tie")}
