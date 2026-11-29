"""T+1 market close timestamp alignment and look-ahead bias prevention (REQ-DATA-001).

When an earnings transcript is published on date T, assigns the tradable execution
timestamp strictly to the market closing price (16:00:00) of the next business day T+1.
"""

from __future__ import annotations

from datetime import datetime, timedelta


class LookAheadBiasError(Exception):
    """Raised when a tradable execution timestamp is <= the market close of publication date T."""


def validate_tradable_timestamp(
    publish_datetime: datetime,
    tradable_datetime: datetime,
) -> datetime:
    """Validate that `tradable_datetime` occurs strictly after the 16:00:00 close of date T (REQ-DATA-001)."""
    pub_close = publish_datetime.replace(hour=16, minute=0, second=0, microsecond=0)
    if tradable_datetime <= pub_close or tradable_datetime.date() <= publish_datetime.date():
        raise LookAheadBiasError(
            f"Look-ahead bias detected: tradable_datetime {tradable_datetime.isoformat()} "
            f"must be strictly greater than market close of publication date {pub_close.isoformat()}."
        )
    return tradable_datetime


def align_timestamp(
    publish_datetime: datetime,
    proposed_tradable_datetime: datetime | None = None,
) -> datetime:
    """Assign the tradable execution timestamp for a transcript published on date T to the
    closing price (16:00:00) of the next trading day T+1 (REQ-DATA-001).

    Parameters
    ----------
    publish_datetime : datetime
        Exact publication timestamp of the earnings call transcript on date T.
    proposed_tradable_datetime : datetime | None, default=None
        Optional override to validate; raises `LookAheadBiasError` if `<=` date T close.

    Returns
    -------
    tradable_close : datetime
        Datetime aligned to 16:00:00 on the next business day T+1 (preserving tzinfo).
    """
    if proposed_tradable_datetime is not None:
        return validate_tradable_timestamp(publish_datetime, proposed_tradable_datetime)

    next_day = publish_datetime + timedelta(days=1)
    # Advance past Saturday (5) and Sunday (6) to the next NYSE trading day
    while next_day.weekday() >= 5:
        next_day += timedelta(days=1)

    tradable_close = next_day.replace(hour=16, minute=0, second=0, microsecond=0)
    return validate_tradable_timestamp(publish_datetime, tradable_close)
