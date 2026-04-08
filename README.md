<p align="center">
  <h1 align="center">🔬 Do Homogeneous LLM Agents Create Flash Crashes?</h1>
  <p align="center">
    <strong>Computational Asymmetry Theory and Systemic Risk in AI-Mediated Financial Markets</strong>
  </p>
  <p align="center">
    <a href="https://arxiv.org/abs/XXXX.XXXXX"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg"></a>
    <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
    <a href="https://www.python.org/downloads/"><img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12+-3776AB.svg"></a>
    <img alt="Runs" src="https://img.shields.io/badge/Monte_Carlo-160_runs-green.svg">
  </p>
</p>

---

## 📄 Paper

> **Bhavya Dhoot** and **K. Parthiban**  
> School of Computer Science and Engineering, **Vellore Institute of Technology**, Vellore, India  
> Submitted to *Financial Innovation* (Springer Nature)

**Abstract.** The rapid adoption of large language models (LLMs) in algorithmic trading raises a novel systemic risk question: *what happens when multiple market participants deploy the same foundation model?* We introduce **Computational Asymmetry Theory (CAT)**, which posits that homogeneity in LLM architectures creates correlated decision-making pathways that amplify flash crashes. In a 160-run Monte Carlo experiment with 500 heterogeneous agents, we demonstrate that increasing LLM homogeneity from *H* = 0 to *H* = 1 raises mean maximum drawdown by **30.3%** overall — reaching **+44.8%** under fat-finger shocks — providing the first quantitative evidence that LLM monoculture constitutes a systemic fragility.

---

## 🏗️ Repository Structure

```
.
├── config/                     # YAML experiment configurations
│   ├── experiment_config.yaml  # Base single-run config
│   ├── reduced_sweep_config.yaml  # Production 160-run sweep
│   ├── fast_sweep_config.yaml  # Quick validation sweep
│   └── test_sweep_config.yaml  # Unit test config
│
├── src/                        # Core simulation modules
│   ├── __init__.py
│   ├── lob.py                  # Continuous double-auction Limit Order Book
│   ├── agents.py               # LLM, Zero-Intelligence, Human-Proxy agents
│   ├── abm.py                  # Mesa-based Agent-Based Model
│   ├── hawkes.py               # Hawkes process MLE estimator
│   ├── metrics.py              # Kyle's λ, absorption ratio, drawdown metrics
│   └── stress.py               # Fat-finger and news-shock injectors
│
├── experiments/                # Experiment runners
│   ├── run_sweep.py            # Parallel Monte Carlo sweep (ProcessPoolExecutor)
│   ├── run_single.py           # Single-run launcher
│   └── validate.py             # Validation suite
│
├── notebooks/
│   ├── analysis.ipynb          # Analysis & visualisation notebook
│   └── generate_notebook.py    # Notebook generator script
│
├── results/
│   ├── master_results.parquet  # Aggregated 160-run results
│   ├── raw/                    # Per-run Parquet files (160 files)
│   ├── figures/                # Publication-ready figures (PNG + PDF)
│   ├── tables/                 # LaTeX tables
│   └── analysis_report.html    # Executed notebook HTML archive
│
├── requirements.txt            # Python dependencies
├── CITATION.cff                # Citation metadata
├── LICENSE                     # MIT License
└── README.md                   # This file
```

> **Note:** The LaTeX manuscript is maintained separately and submitted
> to the journal directly. It is not included in this repository.

---

## 🔑 Key Results

| Metric | *H* = 0.0 | *H* = 1.0 | Change |
|:-------|----------:|----------:|-------:|
| Max Drawdown (%) | 2.00 ± 0.94 | 2.61 ± 1.26 | **+30.3%** |
| Hawkes *n** (post) | 0.0000 | 0.0087 | Non-zero onset |
| Action Correlation | 0.0252 | 0.0257 | +2.0% |
| Recovery Half-Life (ticks) | 6.2 | 11.1 | **+79%** |

**Scenario breakdown:**

| Scenario | Drawdown at *H* = 0 | Drawdown at *H* = 1 | Amplification |
|:---------|--------------------:|--------------------:|--------------:|
| Fat-Finger | 1.89% | 2.74% | **+44.8%** |
| News Shock | 2.11% | 2.48% | **+17.3%** |

---

## 🚀 Quick Start

### Prerequisites

- Python ≥ 3.12
- API keys (for live mode only):
  - `NVIDIA_API_KEY` — for Gemma-3-27B-IT via NVIDIA NIM
  - `OPENAI_API_KEY` — for GPT-4o-Mini via OpenAI

### Installation

```bash
git clone https://github.com/bhavyadhoot/llm-flash-crash-cat.git
cd llm-flash-crash-cat
pip install -r requirements.txt
```

### Run the Production Sweep (Mock Mode)

```bash
python experiments/run_sweep.py --config config/reduced_sweep_config.yaml
```

This executes 160 Monte Carlo runs (4 homogeneity × 2 fractions × 2 scenarios × 10 replications) using deterministic mock LLM clients for reproducibility.

### Run a Single Simulation

```bash
python experiments/run_single.py
```

### Analyse Results

```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## 🧪 Experimental Design

| Parameter | Values |
|:----------|:-------|
| LLM Homogeneity (*H*) | {0.0, 0.4, 0.8, 1.0} |
| LLM Market Share (*F*) | {0.20, 0.50} |
| Stress Scenario | {Fat-Finger, News Shock} |
| MC Replications | 10 per cell |
| Total Agents | 500 (ZI + Human-Proxy + LLM) |
| Simulation Length | 1,000 ticks |
| Stress Onset | Tick 400 |
| **Total Runs** | **160** |

---

## 📊 Figures

<table>
  <tr>
    <td><img src="results/figures/fig1_cat_hypothesis.png" width="100%"><br><sub>Fig 1: CAT Hypothesis Tests</sub></td>
  </tr>
  <tr>
    <td><img src="results/figures/fig2_mechanism.png" width="100%"><br><sub>Fig 2: Mechanism Decomposition</sub></td>
  </tr>
  <tr>
    <td><img src="results/figures/fig3_regulatory.png" width="100%"><br><sub>Fig 3: Regulatory Implications</sub></td>
  </tr>
</table>

---

## 🧠 Computational Asymmetry Theory (CAT)

**Core idea:** When autonomous trading agents share the same computational substrate (foundation model), their latent representations of market states become correlated. Under stress, this correlation collapses into synchronised selling cascades that are **self-exciting** (Hawkes process dynamics).

**Three mechanisms:**
1. **Shared tokenisation** — identical parsing of market signals
2. **Common attention patterns** — correlated internal representations under stress
3. **RLHF-induced correlation** — shared loss-aversion bias from alignment training

The theory generates 5 testable hypotheses (H1–H5); we find strong support for H1, H2, H3, mixed results for H4, and identify H5 as requiring higher-resolution sweeps.

---

## 📚 Citation

```bibtex
@article{dhoot2025llm_flash_crash,
  title   = {Do Homogeneous {LLM} Agents Create Flash Crashes?
             {Computational} Asymmetry Theory and Systemic Risk
             in {AI}-Mediated Financial Markets},
  author  = {Dhoot, Bhavya and Parthiban, K.},
  journal = {Financial Innovation},
  year    = {2025},
  note    = {Under review}
}
```

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

## 👥 Authors

| Name | Role | Email | Affiliation |
|:-----|:-----|:------|:------------|
| **Bhavya Dhoot** | Lead Author | bhavya.dhoot2023@vitstudent.ac.in | VIT Vellore |
| **Prof. K. Parthiban** | Supervisor | k.parthiban@vit.ac.in | VIT Vellore |

---

<p align="center">
  <sub>School of Computer Science and Engineering · Vellore Institute of Technology · Vellore, Tamil Nadu, India</sub>
</p>
