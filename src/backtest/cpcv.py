"""Combinatorial Purged Cross-Validation (CPCV) enforcing an embargo window of
`N = horizon + 5` days immediately following each test block (REQ-BKT-001).
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterator

import numpy as np
import pandas as pd


class DataLeakageError(Exception):
    """Raised if the temporal intersection of training and testing (or embargo) sets is > 0."""


def validate_no_split_leakage(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    embargo_idx: np.ndarray | None = None,
) -> None:
    """Verify zero intersection between training and testing/embargo index arrays (REQ-BKT-001)."""
    if len(np.intersect1d(train_idx, test_idx)) > 0:
        raise DataLeakageError("REQ-BKT-001 violation: Training and testing indices intersect.")
    if embargo_idx is not None and len(np.intersect1d(train_idx, embargo_idx)) > 0:
        raise DataLeakageError("REQ-BKT-001 violation: Training and embargo indices intersect.")


def generate_purged_splits(
    dates: pd.DatetimeIndex,
    horizon: int = 20,
    n_groups: int = 6,
    k_test: int = 2,
    test_block_bounds: tuple[int, int] | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Generate CPCV `(train_indices, test_indices)` pairs enforcing an embargo window of
    `N = horizon + 5` days immediately following each test block (REQ-BKT-001).

    Guardrail:
        - Drops all training observations occurring within `embargo_days = horizon + 5`
          immediately following each test block `[test_end + 1, test_end + horizon + 5]`.
        - Also purges pre-test training observations whose forward `horizon`-day label
          window overlaps with `test_start` (`[test_start - horizon, test_start - 1]`).
        - Raises `DataLeakageError` if any temporal intersection occurs between train and test.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")

    n_obs = len(dates)
    all_idx = np.arange(n_obs, dtype=int)
    embargo_days = int(horizon) + 5
    purge_days = int(horizon)

    if test_block_bounds is not None:
        t_start, t_end = int(test_block_bounds[0]), int(test_block_bounds[1])
        test_idx = np.arange(t_start, min(t_end + 1, n_obs), dtype=int)

        forbidden_mask = np.zeros(n_obs, dtype=bool)
        p_start = max(0, t_start - purge_days)
        e_end = min(n_obs - 1, t_end + embargo_days)
        forbidden_mask[p_start : e_end + 1] = True

        train_idx = all_idx[~forbidden_mask]
        embargo_idx = np.arange(t_end + 1, e_end + 1, dtype=int)
        validate_no_split_leakage(train_idx, test_idx, embargo_idx)
        yield train_idx, test_idx
        return

    groups = np.array_split(all_idx, max(int(n_groups), 2))
    k = min(max(int(k_test), 1), len(groups) - 1)

    for combo in combinations(range(len(groups)), k):
        test_idx = np.concatenate([groups[g] for g in combo])
        forbidden_mask = np.zeros(n_obs, dtype=bool)
        forbidden_mask[test_idx] = True

        for g in combo:
            g_arr = groups[g]
            t_start, t_end = int(g_arr[0]), int(g_arr[-1])
            p_start = max(0, t_start - purge_days)
            e_end = min(n_obs - 1, t_end + embargo_days)
            forbidden_mask[p_start : e_end + 1] = True

        train_idx = all_idx[~forbidden_mask]
        validate_no_split_leakage(train_idx, test_idx)
        yield train_idx, test_idx
