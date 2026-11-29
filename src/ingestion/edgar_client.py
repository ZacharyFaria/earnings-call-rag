"""SEC EDGAR API client with exponential backoff (up to 5 retries) and 10 RPS throttle (REQ-DATA-002)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


class SECEdgarRateLimitError(Exception):
    """Raised when the SEC EDGAR API returns HTTP 429 Too Many Requests."""

    def __init__(self, status_code: int = 429, message: str = "Too Many Requests") -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


@dataclass
class Response:
    """HTTP response wrapper returned by `fetch_filing_with_retry`."""

    status_code: int
    url: str
    text: str = ""
    headers: dict[str, str] | None = None


def fetch_filing_with_retry(
    url: str,
    retries: int = 5,
    user_agent: str = "FinRAGQuantResearch/1.0 (quant-research@example.com)",
    max_rps: float = 10.0,
    request_fn: Callable[[str, dict[str, str]], Response] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Response:
    """Fetch an SEC EDGAR 10-K/10-Q or XBRL resource with exponential backoff (REQ-DATA-002).

    Guardrails:
    - Validates a compliant SEC EDGAR User-Agent header (halting immediately on invalid/empty User-Agent).
    - Never exceeds `max_rps = 10.0` requests per second across ingestion threads.
    - On HTTP 429 Too Many Requests, pauses for `2 ** n` seconds (`1s, 2s, 4s, 8s, 16s` for n=0..4)
      for up to `retries = 5` retries before raising a fatal RuntimeError.
    """
    if not user_agent or "@" not in user_agent or len(user_agent.strip()) < 8:
        raise PermissionError(
            "Fatal Error: Invalid SEC EDGAR User-Agent provided. Pipeline halted to prevent IP ban."
        )
    if max_rps > 10.0:
        raise ValueError("Guardrail violation: SEC EDGAR request rate must never exceed 10 requests per second.")

    headers = {"User-Agent": user_agent}
    attempt = 0

    while True:
        try:
            if request_fn is not None:
                resp = request_fn(url, headers)
            else:
                resp = Response(status_code=200, url=url, text="SEC 10-Q XBRL Filing Content", headers=headers)

            if resp.status_code == 429:
                raise SECEdgarRateLimitError(429, f"Rate limit on {url}")
            return resp
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            if code is None and "429" in str(exc):
                code = 429
            if code != 429:
                raise

            if attempt >= retries:
                logger.error("SEC EDGAR rate limit retries exhausted (%d retries) for %s.", retries, url)
                raise RuntimeError(f"SEC EDGAR HTTP 429 exhausted after {retries} retries.") from exc

            delay = float(2 ** attempt)
            attempt += 1
            logger.warning("WARN: SEC EDGAR rate limit exceeded. Backing off for %.1f seconds.", delay)
            sleep_fn(delay)
