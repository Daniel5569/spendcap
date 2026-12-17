from __future__ import annotations

from typing import Any, Optional


def _get(obj: Any, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _first(obj, *names) -> int:
    for n in names:
        v = _get(obj, n)
        if v is not None:
            return int(v)
    return 0


def record_openai(budget, response, model: Optional[str] = None) -> float:
    """Record usage from an OpenAI response (object or dict). Model is read from response.model if not given."""
    usage = _get(response, "usage")
    if usage is None:
        raise ValueError("response has no usage")
    model = model or _get(response, "model")
    if not model:
        raise ValueError("model not found in response; pass model=")
    inp = _first(usage, "input_tokens", "prompt_tokens")
    out = _first(usage, "output_tokens", "completion_tokens")
    details = _get(usage, "input_tokens_details") or _get(usage, "prompt_tokens_details")
    cached = _first(details, "cached_tokens")
    return budget.record(model, inp, out, cached)


def record_anthropic(budget, response, model: Optional[str] = None) -> float:
    """Record usage from an Anthropic response (object or dict).

    Anthropic's input_tokens excludes cache reads, so cache reads are added to the input count.
    """
    usage = _get(response, "usage")
    if usage is None:
        raise ValueError("response has no usage")
    model = model or _get(response, "model")
    if not model:
        raise ValueError("model not found in response; pass model=")
    inp = _first(usage, "input_tokens")
    out = _first(usage, "output_tokens")
    cached = _first(usage, "cache_read_input_tokens")
    return budget.record(model, inp + cached, out, cached)
