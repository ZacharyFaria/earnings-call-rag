"""Unit and BDD tests for REQ-LLM-001, REQ-LLM-002, REQ-CAL-001, and REQ-BKT-001."""

from __future__ import annotations

from json import JSONDecodeError

import numpy as np
import pandas as pd
import pytest

from src.backtest.cpcv import (
    DataLeakageError,
    generate_purged_splits,
    validate_no_split_leakage,
)
from src.backtest.engine import (
    run_ablation_and_slippage_stress_test,
    run_finrag_pipeline,
)
from src.inference.llm_client import (
    extract_sentiment_json,
    safe_extract_with_fallback,
)
from src.models.calibration import (
    calibrate_scores,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
)


def test_req_llm_001_strict_json_schema_validation() -> None:
    """REQ-LLM-001: Reject markdown backticks or conversational preamble; parse strict raw JSON in [-1.0, 1.0]."""
    valid_raw = '{"ceo_sentiment": 0.72, "cfo_sentiment": 0.48, "guidance_revision": 0.65, "macro_hedging": 0.25}'
    parsed = extract_sentiment_json(
        "Extract financial tone",
        "CFO raised operating margin guidance",
        raw_response_override=valid_raw,
    )
    assert parsed["ceo_sentiment"] == pytest.approx(0.72)
    assert parsed["cfo_sentiment"] == pytest.approx(0.48)
    assert -1.0 <= parsed["ceo_sentiment"] <= 1.0
    assert -1.0 <= parsed["cfo_sentiment"] <= 1.0

    markdown_wrapped = "Here is the JSON:\n```json\n" + valid_raw + "\n```"
    with pytest.raises(JSONDecodeError):
        extract_sentiment_json("Extract financial tone", "Context", raw_response_override=markdown_wrapped)

    out_of_bounds = '{"ceo_sentiment": 1.45, "cfo_sentiment": 0.20}'
    with pytest.raises(ValueError, match="must lie within"):
        extract_sentiment_json("Extract financial tone", "Context", raw_response_override=out_of_bounds)


def test_req_llm_002_retry_and_neutral_fallback() -> None:
    """REQ-LLM-002: Retry up to 3 times on malformed JSON and emit 0.0 neutral fallback on 3 consecutive failures."""
    attempts = 0

    def always_malformed(_prompt: str, _context: str, _attempt: int) -> str:
        nonlocal attempts
        attempts += 1
        return "Sure! ```json {bad json} ```"

    fallback = safe_extract_with_fallback(
        "Extract sentiment",
        context="Transcript snippet",
        generator_fn=always_malformed,
        max_retries=3,
    )
    assert attempts == 3
    assert fallback["ceo_sentiment"] == 0.0
    assert fallback["cfo_sentiment"] == 0.0

    # Succeeds on 2nd attempt
    recover_attempts = 0

    def recover_on_second(_prompt: str, _context: str, attempt: int) -> str:
        nonlocal recover_attempts
        recover_attempts += 1
        if attempt == 1:
            return "Invalid preamble"
        return '{"ceo_sentiment": 0.55, "cfo_sentiment": -0.25, "guidance_revision": 0.15, "macro_hedging": 0.20}'

    recovered = safe_extract_with_fallback(
        "Extract sentiment",
        context="Transcript snippet",
        generator_fn=recover_on_second,
        max_retries=3,
    )
    assert recover_attempts == 2
    assert recovered["ceo_sentiment"] == pytest.approx(0.55)
    assert recovered["cfo_sentiment"] == pytest.approx(-0.25)


def test_req_cal_001_out_of_sample_probability_calibration() -> None:
    """REQ-CAL-001: Map raw sentiment vectors to calibrated probability strictly in (0.0, 1.0) without look-ahead."""
    rng = np.random.default_rng(42)
    X_prior = rng.normal(0.0, 0.5, size=(160, 4))
    car_prior = 1.1 * X_prior[:, 0] + 1.6 * X_prior[:, 1] + 1.3 * X_prior[:, 2] - 0.8 * X_prior[:, 3] + rng.normal(0.0, 0.5, size=160)

    platt_model = fit_platt_calibrator(X_prior, car_prior)
    prob = calibrate_scores(np.array([0.65, 0.50, 0.45, -0.30]), platt_model)
    assert isinstance(prob, float)
    assert 0.0 < prob < 1.0

    iso_model = fit_isotonic_calibrator(X_prior[:, 0], car_prior)
    iso_prob = float(iso_model.predict([0.65])[0])
    assert 0.0 < iso_prob < 1.0


def test_req_bkt_001_purged_walk_forward_embargo_and_leakage_guard(
    business_dates: pd.DatetimeIndex,
) -> None:
    """REQ-BKT-001: With horizon=20, purge/embargo drops all training rows in the 25 observations after each test block."""
    horizon = 20
    # Test explicit single block bounds
    single_split = list(
        generate_purged_splits(business_dates, horizon=horizon, test_block_bounds=(80, 119))
    )
    assert len(single_split) == 1
    train_idx, test_idx = single_split[0]
    embargoed_indices = set(range(120, 120 + horizon + 5))
    assert embargoed_indices.isdisjoint(set(train_idx.tolist()))

    # Test combinatorial purged splits across 6 groups with k_test=2 (C(6,2) = 15 splits)
    splits = list(generate_purged_splits(business_dates, horizon=horizon, n_groups=6, k_test=2))
    assert len(splits) == 15
    for tr_idx, te_idx in splits:
        validate_no_split_leakage(tr_idx, te_idx)

    with pytest.raises(DataLeakageError):
        validate_no_split_leakage(np.array([0, 1, 2, 10]), np.array([10, 11, 12]))


def test_end_to_end_benchmark_and_ablation_targets() -> None:
    """Verify end-to-end synthetic RAG + Platt calibration pipeline meets quantitative IC and DSR targets."""
    report = run_finrag_pipeline(num_events=400, horizon=20, cost_bps=10.0, num_trials=50, seed=42)
    assert report["t_plus_1_alignment_verified"] is True
    assert report["information_coefficient_by_horizon"]["ic_20d"] >= 0.04
    assert report["pead_portfolio_performance"]["deflated_sharpe_ratio_z_score"] >= 1.50
    assert report["pead_portfolio_performance"]["deflated_sharpe_ratio_probability"] >= 0.95
    assert report["retrieval_and_extraction_quality"]["recall_at_5_dense_bge"] >= 0.85
    assert report["retrieval_and_extraction_quality"]["extraction_accuracy_vs_hand_labeled"] >= 0.92
    assert report["retrieval_and_extraction_quality"]["citation_faithfulness_rate"] >= 0.95

    ablation = run_ablation_and_slippage_stress_test(num_events=400, horizon=20, cost_bps=10.0, num_trials=50, seed=42)
    models = ablation["model_comparison"]
    assert (
        models["4_Speaker_RAG_Llama3_Platt_Calibrated (Proposed)"]["ic_20d"]
        > models["3_FinBERT_Encoder_Baseline (512-Token Truncated)"]["ic_20d"]
        > models["1_Loughran_McDonald_Dictionary_Baseline"]["ic_20d"]
    )
