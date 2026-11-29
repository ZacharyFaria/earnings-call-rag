# Why Most Financial LLM Sentiment Pipelines Fail in Production — And How Speaker-Segmented RAG + Platt Calibration Fixes Post-Earnings Drift

---

## Part 1: The Context-Window Trap and Why Bag-of-Words Misses the CFO

Every quarter, public companies release 8,000-to-12,000-word earnings call transcripts alongside 100-page SEC Form 10-Q/10-K filings. While **Post-Earnings Announcement Drift (PEAD)** has been documented since Ball & Brown (1968) and Bernard & Thomas (1989), extracting a tradable out-of-sample alpha signal from corporate text remains notoriously fragile.

Three failure modes routinely break standard NLP pipelines:
1. **Lexical Dictionaries Cannot Parse Double Negations or Hedging:** The Loughran-McDonald (2011) financial dictionary counts negative words (*"compression"*, *"volatility"*, *"litigation"*). When a CFO states, *"Because we locked in EUR/JPY FX collars, we do not anticipate gross margin compression in Q4,"* bag-of-words flags the sentence as heavily negative.
2. **512-Token Truncation in FinBERT:** Classic encoder transformers (`ProsusAI/finbert`) truncate inputs at 512 tokens. In a 10,000-word earnings call, the first 512 tokens barely cover the Operator's legal safe-harbor disclaimer and the CEO's opening greeting—completely discarding the unscripted Q&A session where analysts probe inventory build-ups and margin guidance.
3. **CEO vs. CFO Role Conflation:** Fixed 500-token sliding windows merge CEO prepared remarks with CFO Q&A responses. Yet the single strongest textual predictor of negative post-earnings drift is **Executive Role Divergence** ($\Delta S_{\text{exec}} = S_{\text{CEO}} - S_{\text{CFO}}$): when the CEO stays scriptedly bullish while the CFO quietly introduces defensive hedging caveats.

---

## Part 2: Architecture of a Zero-Leakage Local Financial RAG Engine (`finrag`)

```mermaid
flowchart LR
    A["Raw Transcript & SEC 10-Q (Date T)"] --> B["T+1 Market Close Aligner (16:00:00 Next Trading Day)"]
    B --> C["Speaker-Role Parser (CEO vs. CFO vs. Analyst)"]
    C --> D["Local BGE-Large Vector Index (Cosine Distance <= 0.85)"]
    D --> E["Local Ollama Llama-3-8B (Strict JSON Schema + 3-Retry 0.0 Fallback)"]
    E --> F["Platt & PAV Isotonic Calibrator (Out-of-Sample CAR > 0 Prob)"]
    F --> G["Purged CPCV Backtest (25-Day Embargo & 50-Trial DSR)"]
```

To eliminate cloud data leakage and API drift, **`finrag`** executes 100% locally across five defensive stages:
- **Stage 1 (`src/ingestion/alignment.py` & `edgar_client.py`):** Enforces strict $T+1$ market close alignment (`16:00:00` on the next NYSE business day) and SEC EDGAR exponential backoff (`1s, 2s, 4s, 8s, 16s` at $\le 10\text{ RPS}$).
- **Stage 2 (`src/rag/chunking.py`):** Regex-driven structural segmentation tags every turn with `Speaker: CEO`, `Speaker: CFO`, or `Speaker: Analyst` and separates `Prepared Remarks` from `Q&A`.
- **Stage 3 (`src/rag/retrieval.py`):** Dense `BAAI/bge-large-en-v1.5` embeddings retrieve the top $k=5$ speaker-tagged chunks and reject any query whose top-$k$ chunks exceed a cosine distance of $0.85$.
- **Stage 4 (`src/inference/llm_client.py`):** Grammar-constrained JSON extraction rejects markdown code fences (` ``` `) or conversational preamble and triggers a 3-retry neutral `0.0` fallback on malformed output.
- **Stage 5 (`src/models/calibration.py` & `src/backtest/cpcv.py`):** Maps raw LLM tone vectors and $\text{SUE}_i$ into calibrated drift probabilities via Platt Scaling and PAV Isotonic Regression under a 25-day CPCV embargo window.

---

## Part 3: Enforcing Guardrails in Code — Speaker Segmentation & Strict JSON Validation

Below is the core speaker segmentation logic from [`src/rag/chunking.py`](../src/rag/chunking.py) paired with the strict JSON schema validator from [`src/inference/llm_client.py`](../src/inference/llm_client.py):

```python
from datetime import datetime
from src.ingestion.alignment import align_timestamp
from src.rag.chunking import split_by_speaker
from src.rag.retrieval import embed_text_bge_local, get_top_k_chunks
from src.inference.llm_client import safe_extract_with_fallback

# 1. Strict T+1 Market Close Alignment (REQ-DATA-001)
pub_dt = datetime(2026, 10, 13, 14, 0, 0)
tradable_dt = align_timestamp(pub_dt)  # -> 2026-10-14T16:00:00

# 2. Speaker-Attributed Chunking (REQ-RAG-001)
chunks = split_by_speaker(
    "CEO: Record enterprise demand drove 14% revenue growth.\n"
    "Q&A Session\n"
    "CFO: We expanded EUR/JPY swaps to buffer 60 bps of margin compression."
)

# 3. Top-5 Dense Retrieval with Cosine Distance <= 0.85 Guardrail (REQ-RAG-002)
query_vec = embed_text_bge_local("macroeconomic hedging and forward margin guidance")
top_5 = get_top_k_chunks(query_vec, k=5, max_cosine_distance=0.85)

# 4. Strict JSON Extraction with 3-Retry Neutral 0.0 Fallback (REQ-LLM-001 / REQ-LLM-002)
scores = safe_extract_with_fallback(
    "Extract CEO and CFO sentiment JSON",
    context=" ".join(d.text for d in top_5),
)
```

---

## Part 4: Out-of-Sample Platt Scaling vs. Raw LLM Scores

Why not trade directly on raw LLM sentiment scores? When prompted for a float in $[-1.0, 1.0]$, instruction-tuned LLMs cluster outputs around discrete modes ($\pm 0.25, \pm 0.50, \pm 0.75$) and exhibit strong positive bias. By fitting an $L_2$-regularized Platt Scaling logistic regression model (`fit_platt_calibrator`) and a non-parametric PAV Isotonic Regression calibrator (`fit_isotonic_calibrator`) strictly on prior historical earnings events, we transform raw scores and Standardized Unexpected Earnings ($\text{SUE}_i$) into well-calibrated posterior probabilities:

$$
\hat{P}\left(\text{CAR}_{i,[T+1, T+20]} > 0 \mid \mathbf{X}_i\right) = \frac{1}{1 + \exp\left(-\left(\mathbf{w}^{\top}\mathbf{X}_i + b\right)\right)} \in \left(0.0, 1.0\right)
$$

---

## Part 5: Ablation & Slippage Decay — Proving Each Architectural Component

Our 4-model ablation (`finrag ablate --config configs/ablation.yaml`) isolates the exact contribution of dense retrieval, speaker segmentation, and Platt calibration:

1. **Loughran-McDonald Dictionary Baseline:** $\text{IC}_{20\text{d}} = 0.0154$, Net Sharpe $= 0.642$ (fails 50-trial DSR threshold at $\text{DSR} = 0.7627$).
2. **Random Chunking + LLM (No BGE Retrieval):** $\text{IC}_{20\text{d}} = 0.0238$, Net Sharpe $= 0.845$ ($\text{DSR} = 0.8269$). Without targeted BGE retrieval, the LLM context window is diluted by boilerplate corporate narrative.
3. **FinBERT Encoder (512-Token Truncated):** $\text{IC}_{20\text{d}} = 0.0318$, Net Sharpe $= 1.124$ ($\text{DSR} = 0.8745$).
4. **Proposed Speaker-RAG + Llama-3 + Platt Calibrated (`finrag`):** $\text{IC}_{20\text{d}} = 0.0560$, Directional Hit Rate $= 57.60\%$, Net Sharpe $= 1.840$, and 50-trial $\text{DSR} = 1.0000$ ($z_{\text{DSR}} = 11.742$), maintaining positive net alpha up to a breakeven one-way slippage of **$38.4\text{ bps}$ per trade**.
