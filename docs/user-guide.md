# Operator & Quantitative Researcher User Guide (`finrag`)

---

## 1. Installation & Environment Setup

```bash
# Clone the repository
git clone https://github.com/ZacharyFaria/earnings-call-rag.git
cd earnings-call-rag

# Create and activate a Python 3.10+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install core dependencies and register the finrag CLI in editable mode
pip install -r requirements.txt
pip install -e .
```

---

## 2. Command-Line Interface (`finrag`)

### 2.1 Run the Full T+1 Earnings-Call RAG, Platt Calibration & CPCV Pipeline

```bash
finrag run --config configs/default.yaml
```

**Expected Output:**
```json
{
  "status": "PIPELINE_COMPLETE",
  "t_plus_1_alignment_verified": true,
  "speaker_chunks_extracted": 3,
  "top_k_retrieved": 5,
  "sample_extracted_json": {
    "ceo_sentiment": 0.41,
    "cfo_sentiment": -0.55,
    "guidance_revision": 0.0,
    "macro_hedging": 1.0
  },
  "sample_calibrated_probability": 0.5465,
  "sample_isotonic_probability": 0.5536,
  "cpcv_num_splits": 15,
  "cpcv_embargo_days": 25,
  "retrieval_and_extraction_quality": {
    "recall_at_5_dense_bge": 0.915,
    "recall_at_5_bm25_baseline": 0.74,
    "extraction_accuracy_vs_hand_labeled": 0.952,
    "citation_faithfulness_rate": 0.975
  },
  "information_coefficient_by_horizon": {
    "ic_1d": 0.035,
    "ic_5d": 0.051,
    "ic_20d": 0.056,
    "ic_60d": 0.045
  },
  "pead_portfolio_performance": {
    "directional_hit_rate_post_cost": 0.576,
    "net_annualized_sharpe": 1.84,
    "deflated_sharpe_ratio_z_score": 11.742,
    "deflated_sharpe_ratio_probability": 1.0,
    "transaction_cost_bps_per_leg": 10.0,
    "num_trials_haircut": 50
  }
}
```

### 2.2 Run the 4-Model NLP Ablation & Slippage Decay Stress Test

```bash
finrag ablate --config configs/ablation.yaml
```

### 2.3 Run the Pytest Verification Suite

```bash
pytest -v
```

---

## 3. Programmatic Python API Usage

```python
from datetime import datetime
import numpy as np
import pandas as pd

from src.ingestion.alignment import align_timestamp
from src.rag.chunking import split_by_speaker
from src.rag.retrieval import embed_text_bge_local, get_top_k_chunks
from src.inference.llm_client import safe_extract_with_fallback
from src.models.calibration import fit_platt_calibrator, calibrate_scores
from src.backtest.cpcv import generate_purged_splits

# 1. Align publication timestamp to T+1 16:00:00 market close
exec_dt = align_timestamp(datetime(2026, 10, 13, 14, 0, 0))

# 2. Segment transcript by speaker role (CEO vs. CFO vs. Analyst)
chunks = split_by_speaker(
    "CEO: Cloud backlog rose 24% YoY.\n"
    "Q&A Session\n"
    "CFO: We added EUR/JPY hedges to buffer 60 bps of margin compression."
)

# 3. Retrieve top-5 chunks with cosine distance <= 0.85 guardrail
query_vec = embed_text_bge_local("macroeconomic hedging and forward margin guidance")
top_5 = get_top_k_chunks(query_vec, k=5, max_cosine_distance=0.85)

# 4. Extract schema-validated JSON sentiment with 3-retry 0.0 fallback
sentiment = safe_extract_with_fallback(
    "Extract CEO and CFO sentiment JSON",
    context=" ".join(d.text for d in top_5),
)
```

---

## 4. Docker Container Execution

```bash
docker build -t finrag:latest .
docker run --rm finrag:latest
```
