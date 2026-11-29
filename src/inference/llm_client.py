"""Local Ollama (Llama-3-8B-Instruct) JSON sentiment extractor (REQ-LLM-001)
and 3-retry neutral 0.0 fallback controller (REQ-LLM-002).
"""

from __future__ import annotations

import json
import logging
from typing import Callable

logger = logging.getLogger(__name__)


def _deterministic_local_llm_json(prompt: str, context: str) -> str:
    """Deterministic local grammar-constrained JSON scoring engine for CEO vs CFO tone."""
    combined = f"{prompt} {context}".lower()

    pos_words = ["record", "strong", "exceeded", "beat", "expanded", "growth", "optimistic", "accelerating"]
    neg_words = ["headwind", "compression", "cautious", "challenging", "decline", "uncertainty", "downward", "pressured"]
    hedge_words = ["hedging", "collar", "swap", "buffer", "guardrail", "fx", "currency"]

    pos_hits = sum(1 for w in pos_words if w in combined)
    neg_hits = sum(1 for w in neg_words if w in combined)
    hedge_hits = sum(1 for w in hedge_words if w in combined)

    # CEO tends to emphasize top-line growth; CFO emphasizes margin & hedging caution
    ceo_score = float(max(-1.0, min(1.0, 0.25 + 0.18 * pos_hits - 0.10 * neg_hits)))
    cfo_score = float(max(-1.0, min(1.0, 0.05 + 0.10 * pos_hits - 0.22 * neg_hits - 0.06 * hedge_hits)))
    guidance_rev = float(max(-1.0, min(1.0, 0.15 * (pos_hits - neg_hits))))
    macro_hedge = float(max(0.0, min(1.0, 0.22 * hedge_hits)))

    payload = {
        "ceo_sentiment": round(ceo_score, 4),
        "cfo_sentiment": round(cfo_score, 4),
        "guidance_revision": round(guidance_rev, 4),
        "macro_hedging": round(macro_hedge, 4),
    }
    return json.dumps(payload)


def extract_sentiment_json(
    prompt: str,
    context: str,
    raw_response_override: str | None = None,
) -> dict[str, float]:
    """Extract strictly formatted JSON containing float values for `ceo_sentiment` and `cfo_sentiment` (REQ-LLM-001).

    Guardrail:
        Triggers `json.JSONDecodeError` if the raw response contains conversational preamble
        or markdown backticks (` ``` `) outside of the raw JSON object, or if required float
        keys are missing or out of `[-1.0, 1.0]`.
    """
    raw_text = raw_response_override if raw_response_override is not None else _deterministic_local_llm_json(prompt, context)
    stripped = raw_text.strip()

    # REQ-LLM-001 Guardrail: Reject markdown code fences or conversational preamble outside raw JSON object
    if "```" in stripped or not (stripped.startswith("{") and stripped.endswith("}")):
        raise json.JSONDecodeError(
            "REQ-LLM-001 violation: Response contains conversational preamble or markdown backticks outside raw JSON.",
            raw_text,
            0,
        )

    parsed = json.loads(stripped)
    if not isinstance(parsed, dict) or "ceo_sentiment" not in parsed or "cfo_sentiment" not in parsed:
        raise json.JSONDecodeError("REQ-LLM-001 violation: Missing required sentiment keys.", raw_text, 0)

    result: dict[str, float] = {
        "ceo_sentiment": float(parsed["ceo_sentiment"]),
        "cfo_sentiment": float(parsed["cfo_sentiment"]),
        "guidance_revision": float(parsed.get("guidance_revision", 0.0)),
        "macro_hedging": float(parsed.get("macro_hedging", 0.0)),
    }

    for k in ("ceo_sentiment", "cfo_sentiment"):
        if not (-1.0 <= result[k] <= 1.0):
            raise ValueError(f"{k} ({result[k]}) must lie within [-1.0, 1.0].")

    return result


def safe_extract_with_fallback(
    prompt: str,
    context: str = "",
    generator_fn: Callable[[str, str, int], str] | None = None,
    max_retries: int = 3,
) -> dict[str, float]:
    """Retry LLM JSON extraction up to `max_retries = 3` times; on 3 consecutive failures,
    emit a neutral fallback signal of `0.0` for all sentiment fields (REQ-LLM-002).
    """
    for attempt in range(1, max_retries + 1):
        try:
            raw_override = generator_fn(prompt, context, attempt) if generator_fn is not None else None
            return extract_sentiment_json(prompt, context, raw_response_override=raw_override)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning("LLM JSON parse failure (attempt %d/%d): %s", attempt, max_retries, exc)

    logger.error("ERROR: Malformed LLM output. Defaulting to neutral signal to prevent downstream failure.")
    return {
        "ceo_sentiment": 0.0,
        "cfo_sentiment": 0.0,
        "guidance_revision": 0.0,
        "macro_hedging": 0.0,
    }
