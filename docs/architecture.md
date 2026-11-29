# System Architecture & Requirements Traceability Specification (`finrag`)

---

## 1. End-to-End Component Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Point-in-Time Ingestion (src/ingestion/)"]
        A1["alignment.py: align_timestamp() -> T+1 16:00:00 Close"]
        A2["edgar_client.py: fetch_filing_with_retry() -> <= 10 RPS & 2^n Backoff"]
    end

    subgraph RAG["2. Speaker-Role RAG (src/rag/)"]
        B1["chunking.py: split_by_speaker() -> CEO / CFO / Analyst Isolation"]
        B2["retrieval.py: get_top_k_chunks() -> Top-5 Cosine Sim (Dist <= 0.85)"]
    end

    subgraph Inference["3. Local LLM JSON Extraction (src/inference/)"]
        C1["llm_client.py: extract_sentiment_json() -> Strict Raw JSON [-1, 1]"]
        C2["llm_client.py: safe_extract_with_fallback() -> 3-Retry 0.0 Neutral Fallback"]
    end

    subgraph Calibration["4. Probability Calibration & CPCV Backtest (src/models/ & src/backtest/)"]
        D1["calibration.py: fit_platt_calibrator() & fit_isotonic_calibrator()"]
        D2["cpcv.py: generate_purged_splits() -> N = horizon + 5 (25d) Embargo"]
        D3["engine.py: run_finrag_pipeline() & run_ablation_and_slippage_stress_test()"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2
    B2 --> C1
    C1 --> C2
    C2 --> D1
    D1 --> D2
    D2 --> D3
```

---

## 2. Requirements-to-Code Traceability Matrix

| Requirement ID | Requirement Summary | Target Module & Function | Verification Test |
| :--- | :--- | :--- | :--- |
| **`REQ-DATA-001`** | Strict $T+1$ (`16:00:00`) market close timestamp alignment; raises `LookAheadBiasError` if execution timestamp $\le \text{Close}(T)$. | [`src/ingestion/alignment.py`](../src/ingestion/alignment.py) (`align_timestamp`, `validate_tradable_timestamp`) | `tests/test_ingestion_and_rag.py::test_req_data_001_t_plus_1_timestamp_alignment` |
| **`REQ-DATA-002`** | SEC EDGAR API rate-limit backoff ($2^n\text{ s}$: `1s, 2s, 4s, 8s, 16s`, up to 5 retries), $\le 10\text{ RPS}$ cap, and compliant `User-Agent` check. | [`src/ingestion/edgar_client.py`](../src/ingestion/edgar_client.py) (`fetch_filing_with_retry`) | `tests/test_ingestion_and_rag.py::test_req_data_002_edgar_rate_limit_exponential_backoff` |
| **`REQ-RAG-001`** | Speaker-role transcript segmentation (`Speaker: CEO`, `Speaker: CFO`, `Speaker: Analyst`) never combining CEO and CFO dialogue. | [`src/rag/chunking.py`](../src/rag/chunking.py) (`split_by_speaker`) | `tests/test_ingestion_and_rag.py::test_req_rag_001_speaker_role_chunking` |
| **`REQ-RAG-002`** | Top-$k$ ($k=5$) dense vector retrieval ordered by descending cosine similarity; rejects any retrieval with cosine distance $> 0.85$. | [`src/rag/retrieval.py`](../src/rag/retrieval.py) (`get_top_k_chunks`, `embed_text_bge_local`) | `tests/test_ingestion_and_rag.py::test_req_rag_002_dense_retrieval_top_k_and_distance_threshold` |
| **`REQ-LLM-001`** | Grammar-constrained JSON sentiment extraction (`ceo_sentiment`, `cfo_sentiment` $\in [-1.0, 1.0]$); raises `JSONDecodeError` on markdown backticks. | [`src/inference/llm_client.py`](../src/inference/llm_client.py) (`extract_sentiment_json`) | `tests/test_llm_calibration_and_cpcv.py::test_req_llm_001_strict_json_schema_validation` |
| **`REQ-LLM-002`** | Retry malformed LLM JSON up to 3 times and emit a `0.0` neutral fallback signal on 3 consecutive failures. | [`src/inference/llm_client.py`](../src/inference/llm_client.py) (`safe_extract_with_fallback`) | `tests/test_llm_calibration_and_cpcv.py::test_req_llm_002_retry_and_neutral_fallback` |
| **`REQ-CAL-001`** | Out-of-sample Platt Scaling (`LogisticRegression`) and PAV Isotonic Regression mapping raw vectors to $(0.0, 1.0)$ probabilities. | [`src/models/calibration.py`](../src/models/calibration.py) (`calibrate_scores`, `fit_platt_calibrator`, `fit_isotonic_calibrator`) | `tests/test_llm_calibration_and_cpcv.py::test_req_cal_001_out_of_sample_probability_calibration` |
| **`REQ-BKT-001`** | Combinatorial Purged Cross-Validation enforcing an embargo window of $N = \text{horizon} + 5$ days after each test fold and raising `DataLeakageError` on overlap. | [`src/backtest/cpcv.py`](../src/backtest/cpcv.py) (`generate_purged_splits`, `validate_no_split_leakage`) | `tests/test_llm_calibration_and_cpcv.py::test_req_bkt_001_purged_walk_forward_embargo_and_leakage_guard` |

---

## 3. Failure-Mode & Defensive Guardrail Catalogue

1. **`LookAheadBiasError` (`src/ingestion/alignment.py`):** Triggered immediately if any downstream backtest attempts to execute an earnings trade on or before the 16:00:00 market close of publication date $T$.
2. **`PermissionError` & `SECEdgarRateLimitError` (`src/ingestion/edgar_client.py`):** Halts immediately if the SEC EDGAR `User-Agent` header lacks an institutional contact identifier, enforces $\le 10\text{ RPS}$, and backs off for $1, 2, 4, 8, 16\text{ s}$ on HTTP 429 before raising a fatal `RuntimeError`.
3. **Cosine Distance Guardrail (`src/rag/retrieval.py`):** Raises `ValueError` (`REQ-RAG-002`) if any of the top-5 retrieved chunks has cosine distance $1 - \cos(\theta) > 0.85$.
4. **Markdown & Schema Rejection (`src/inference/llm_client.py`):** Raises `json.JSONDecodeError` if the LLM output contains markdown code fences (` ``` `) or conversational text outside the raw JSON object, and falls back to `0.0` after 3 retries.
5. **`DataLeakageError` (`src/backtest/cpcv.py`):** Verified on every CPCV split to guarantee zero index intersection between training observations, test folds, and the 25-day post-test embargo window.
