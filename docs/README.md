# `finrag` Documentation Suite — Earnings-Call RAG with Quantitative Sentiment Calibration

Welcome to the institutional documentation suite for **`finrag`**, a 100% local Retrieval-Augmented Generation (RAG) and statistical sentiment calibration engine for Post-Earnings Announcement Drift (PEAD).

---

## Executive Multimedia & Visual Presentations

<p align="center">
  <a href="finrag-infographic.png">
    <img src="finrag-infographic.png" alt="Earnings-Call RAG (finrag) Architecture & Performance Infographic" width="100%" />
  </a>
</p>

| Asset | Format | Description |
| :--- | :---: | :--- |
| **[Architecture & Performance Infographic (`finrag-infographic.png`)](finrag-infographic.png)** | `PNG` | Visual summary of $T+1$ alignment, speaker-role chunking, local BGE retrieval, Llama-3 JSON extraction, Platt/Isotonic calibration, and 4-model ablation benchmarks |
| **[Cinematic Project Overview (`finrag-overview.mp4`)](https://drive.google.com/file/d/1EgOByEgQx3Z7__HQkCu-87dfSXapbJYU/view?usp=sharing)** | `MP4 (Google Drive)` | Narrated deep dive into why financial LLMs fail in production and how speaker-segmented RAG + purged CPCV eliminates look-ahead bias |
| **[Executive Slide Presentation (`finrag-walkthrough.pdf`)](finrag-walkthrough.pdf)** | `PDF` | Complete slide deck covering PEAD mathematics, executive divergence features, Platt scaling, and slippage decay stress tests |

---

## Documentation Index

1. **[Research Whitepaper (`research-paper.md`)](research-paper.md)**  
   Mathematical formulation of strict $T+1$ market close alignment, speaker-role transcript segmentation, `BAAI/bge-large-en-v1.5` cosine similarity retrieval ($d_{\cos} \le 0.85$), grammar-constrained local Llama-3 JSON extraction, out-of-sample Platt Scaling and Pool-Adjacent-Violators (PAV) Isotonic Regression, Combinatorial Purged Cross-Validation (25-day embargo), and the 50-trial Deflated Sharpe Ratio ($\text{DSR}$).
2. **[5-Part Technical Blog Post (`technical-blog-post.md`)](technical-blog-post.md)**  
   Narrative deep dive into why bag-of-words dictionaries and 512-token FinBERT encoders miss CFO Q&A evasion, how speaker-segmented RAG isolates the CEO-CFO divergence signal ($\Delta S_{\text{exec}} = S_{\text{CEO}} - S_{\text{CFO}}$), and what the 4-model ablation and slippage decay curves reveal.
3. **[System Architecture & Requirements Traceability (`architecture.md`)](architecture.md)**  
   Dataflow diagrams, module-level traceability matrix mapping `REQ-DATA-001` through `REQ-BKT-001` to source files and unit tests, and the defensive failure-mode catalogue (`LookAheadBiasError`, `SECEdgarRateLimitError`, `JSONDecodeError`, `DataLeakageError`).
4. **[Validation Methodology & BDD Acceptance Matrix (`validation-methodology.md`)](validation-methodology.md)**  
   Point-in-time temporal integrity protocols, 25-day purged walk-forward embargo rules, and the 10-test `pytest` verification matrix.
5. **[Operator & Researcher User Guide (`user-guide.md`)](user-guide.md)**  
   Step-by-step CLI reference (`finrag run`, `finrag ablate`), Python API quickstart, YAML configuration guide, and Docker container execution.
