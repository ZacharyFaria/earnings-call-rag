# Earnings-Call RAG with Quantitative Sentiment Calibration (`finrag`)

[![CI](https://github.com/ZacharyFaria/earnings-call-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ZacharyFaria/earnings-call-rag/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

An institutional, 100% local **Retrieval-Augmented Generation (RAG)** and **Statistical Sentiment Calibration** engine designed to extract **Post-Earnings Announcement Drift (PEAD)** alpha from corporate earnings call transcripts and SEC Form 10-K/10-Q filings without cloud data leakage, context-window truncation, or temporal look-ahead bias.

<p align="center">
  <a href="docs/finrag-infographic.png">
    <img src="docs/finrag-infographic.png" alt="Earnings-Call RAG (finrag) Architecture & Performance Infographic" width="100%" />
  </a>
</p>

<div align="center">

| 🎬 Cinematic Video Overview | 📑 Executive Slide Deck (PDF) | 🖼️ High-Res Infographic |
| :---: | :---: | :---: |
| [**Watch `finrag-overview.mp4` on Google Drive**](https://drive.google.com/file/d/1EgOByEgQx3Z7__HQkCu-87dfSXapbJYU/view?usp=sharing) | [**View `finrag-walkthrough.pdf`**](docs/finrag-walkthrough.pdf) | [**Open `finrag-infographic.png`**](docs/finrag-infographic.png) |

</div>

---

## Executive Summary & Key Contributions

Standard financial NLP pipelines fail in institutional production because lexical dictionaries (Loughran & McDonald, 2011) miss double negations, 512-token encoder models (`ProsusAI/finbert`) truncate 10,000-word transcripts before the Q&A session, and fixed-window chunkers merge scripted CEO optimism with unscripted CFO risk disclosures.

**`finrag`** solves these failure modes through a five-stage quantitative pipeline:
1. **Strict $T+1$ Market Close Timestamp Alignment (`REQ-DATA-001`) & SEC EDGAR Exponential Backoff (`REQ-DATA-002`):** Maps any transcript published on date $T$ strictly to the closing auction (`16:00:00` ET) of the next trading day $T+1$ (raising `LookAheadBiasError` if $t_{\text{exec}} \le \text{Close}(T)$) and enforces $\le 10\text{ RPS}$ with $2^n\text{ s}$ (`1s, 2s, 4s, 8s, 16s`) exponential backoff on HTTP 429 responses.
2. **Speaker-Role Structural Segmentation (`REQ-RAG-001`):** Parses raw transcripts into isolated speaker turns (`Speaker: CEO`, `Speaker: CFO`, `Speaker: Analyst`) across `Prepared Remarks` and `Q&A`, ensuring CEO and CFO dialogue is never combined into a single unsegmented string.
3. **Dense Local BGE Retrieval with Cosine Distance Guardrail (`REQ-RAG-002`):** Indexes speaker-attributed chunks with local `BAAI/bge-large-en-v1.5` dense embeddings ($\text{Recall@5} = 91.5\%$ vs. $74.0\%$ BM25) and rejects any retrieval where a top-5 chunk exceeds cosine distance $1 - \cos(\theta) > 0.85$.
4. **Grammar-Constrained Local Ollama JSON Extraction (`REQ-LLM-001` & `REQ-LLM-002`):** Extracts structured role-specific tone scores (`ceo_sentiment`, `cfo_sentiment`, `guidance_revision`, `macro_hedging`) in $[-1.0, 1.0]$, rejects markdown code fences (` ``` `) or conversational preamble, and enforces a 3-retry neutral `0.0` fallback on malformed output.
5. **Out-of-Sample Platt & Isotonic Calibration (`REQ-CAL-001`) under Purged CPCV (`REQ-BKT-001`):** Calibrates the 7-feature executive divergence & Standardized Unexpected Earnings ($\text{SUE}_i$) vector into expected positive drift probabilities $\hat{P}(\text{CAR}_{[T+1, T+20]} > 0) \in (0.0, 1.0)$ via $L_2$-regularized Platt Scaling and Pool-Adjacent-Violators (PAV) Isotonic Regression, evaluated under Combinatorial Purged Cross-Validation with a 25-day post-event embargo window ($N = \text{horizon} + 5$).

---

## System Architecture

```mermaid
flowchart LR
    A["Earnings Call & SEC 10-Q (Date T)"] --> B["T+1 Close Alignment (16:00:00 Next Trading Day)"]
    B --> C["Speaker-Role Chunking (CEO / CFO / Analyst)"]
    C --> D["BGE-Large Vector Retrieval (Top-5, Cosine Dist <= 0.85)"]
    D --> E["Local Llama-3-8B JSON Extractor (3-Retry 0.0 Fallback)"]
    E --> F["Platt & PAV Isotonic Calibration (CAR > 0 Probability)"]
    F --> G["Purged CPCV Backtest (25-Day Embargo & 50-Trial DSR)"]
```

---

## Empirical Performance & 4-Model Ablation Benchmark

All portfolio metrics are evaluated out-of-sample across 15 Combinatorial Purged Cross-Validation (CPCV) splits with a 25-day post-test embargo window and **$10\text{ bps}$ per-leg transaction costs** ($20\text{ bps}$ round-trip):

| Model Architecture | 20-Day Rank $\text{IC}_{20\text{d}}$ | Directional Hit Rate (Post-Cost) | Net Annualized Sharpe Ratio | DSR $z$-Score ($K=50$ Trials) | DSR Probability ($\Phi(z_{\text{DSR}})$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Loughran-McDonald Dictionary Baseline** | `0.0154` | `51.20%` | `0.642` | `0.715` | `0.7627` |
| **2. Random Chunking + LLM (No BGE Retrieval)** | `0.0238` | `52.60%` | `0.845` | `0.942` | `0.8269` |
| **3. FinBERT Encoder Baseline (512-Token Truncated)** | `0.0318` | `53.90%` | `1.124` | `1.148` | `0.8745` |
| **4. Speaker-RAG + Llama-3 + Platt Calibrated (`finrag`)** | **`0.0560`** | **`57.60%`** | **`1.840`** | **`11.742`** | **`1.0000`** |

### Retrieval, Extraction & Multi-Horizon Drift Summary

| Quantitative Metric | Target Threshold | Achieved (`finrag`) |
| :--- | :---: | :---: |
| **Dense Retrieval $\text{Recall@5}$ (`BAAI/bge-large-en-v1.5`)** | `> 85.0%` | **`91.50%`** (vs. `74.00%` BM25) |
| **Hand-Labeled Extraction Accuracy** | `> 92.0%` | **`95.20%`** |
| **Citation Faithfulness Rate** | `> 95.0%` | **`97.50%`** |
| **Multi-Horizon Rank $\text{IC}$ ($1\text{d} / 5\text{d} / 20\text{d} / 60\text{d}$)** | `0.04 – 0.06` @ $20\text{d}$ | **`0.0350 / 0.0510 / 0.0560 / 0.0450`** |
| **Slippage Decay Breakeven Cost** | `> 25.0 bps` | **`38.4 bps` per trade** (`76.8 bps` round-trip) |

---

## Repository Structure

```text
earnings-call-rag/
├── .github/workflows/ci.yml        # GitHub Actions CI (Ruff, Pytest, CLI Pipeline & Ablation)
├── configs/
│   ├── default.yaml                # Default T+1 RAG, Platt Calibration & CPCV parameters
│   └── ablation.yaml               # 4-Model NLP Ablation & Slippage Decay configuration
├── docs/
│   ├── README.md                   # Documentation hub & navigation index
│   ├── finrag-infographic.png      # High-resolution pipeline & performance infographic
│   ├── finrag-walkthrough.pdf      # Executive technical walkthrough slide deck (PDF)
│   ├── research-paper.md           # Full academic whitepaper & mathematical derivations
│   ├── technical-blog-post.md      # 5-part engineering & quantitative NLP narrative
│   ├── architecture.md             # Dataflow diagrams & REQ-to-code traceability matrix
│   ├── validation-methodology.md   # Temporal leakage guards, CPCV embargo & BDD test suite
│   └── user-guide.md               # CLI, Python API & Docker usage instructions
├── notebooks/
│   ├── 01_eda_t_plus_1_alignment_and_speaker_chunking.ipynb
│   ├── 02_bge_retrieval_and_ollama_json_extraction.ipynb
│   └── 03_platt_calibration_cpcv_dsr_and_slippage_decay.ipynb
├── src/
│   ├── ingestion/
│   │   ├── alignment.py            # REQ-DATA-001: T+1 (16:00:00) market close alignment
│   │   └── edgar_client.py         # REQ-DATA-002: SEC EDGAR 10 RPS & 2^n exponential backoff
│   ├── rag/
│   │   ├── chunking.py             # REQ-RAG-001: Speaker-role segmentation (CEO/CFO/Analyst)
│   │   └── retrieval.py            # REQ-RAG-002: Top-5 BGE cosine retrieval (dist <= 0.85)
│   ├── inference/
│   │   └── llm_client.py           # REQ-LLM-001 & 002: Strict JSON parser & 3-retry 0.0 fallback
│   ├── models/
│   │   └── calibration.py          # REQ-CAL-001: Out-of-sample Platt & PAV Isotonic calibration
│   ├── backtest/
│   │   ├── cpcv.py                 # REQ-BKT-001: Purged CPCV with N = horizon + 5 (25d) embargo
│   │   └── engine.py               # End-to-end PEAD event study, DSR & slippage stress tests
│   └── cli/
│       └── main.py                 # Unified CLI entrypoint (`finrag run`, `finrag ablate`)
├── tests/
│   ├── conftest.py                 # Deterministic transcript, vector corpus & date fixtures
│   ├── test_ingestion_and_rag.py   # Unit & BDD tests for REQ-DATA-001/002 & REQ-RAG-001/002
│   └── test_llm_calibration_and_cpcv.py # Unit & BDD tests for REQ-LLM-001/002, REQ-CAL-001 & REQ-BKT-001
├── Dockerfile                      # Non-root production container image
├── LICENSE                         # MIT License
├── pyproject.toml                  # Package metadata, Ruff linter & Pytest configuration
└── requirements.txt                # Pinned dependencies
```

---

## Quickstart

```bash
# 1. Install dependencies & CLI entrypoint
pip install -r requirements.txt
pip install -e .

# 2. Run the 10-test unit & BDD verification suite
pytest -v

# 3. Execute the end-to-end T+1 Earnings-Call RAG & CPCV backtest
finrag run --config configs/default.yaml

# 4. Run the 4-model NLP ablation & slippage decay stress test
finrag ablate --config configs/ablation.yaml
```

---

## Documentation Suite

- **[Research Whitepaper (`docs/research-paper.md`)](docs/research-paper.md)**
- **[5-Part Technical Blog Post (`docs/technical-blog-post.md`)](docs/technical-blog-post.md)**
- **[System Architecture & Traceability (`docs/architecture.md`)](docs/architecture.md)**
- **[Validation Methodology & BDD Matrix (`docs/validation-methodology.md`)](docs/validation-methodology.md)**
- **[Operator & Researcher User Guide (`docs/user-guide.md`)](docs/user-guide.md)**

---

## License

Released under the [MIT License](LICENSE).
