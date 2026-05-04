# NELA-PS: Pink Slime News — Temporal Bipartite Graph Analysis

**Course:** MATH/CS Random Graphs — Spring 2026, George Mason University  
**Dataset:** NELA-PS (Pink Slime news corpus)

---

## Project structure

```
project/
├── data/
│   ├── nela_ps_newsdata_sample.csv     200-article development sample
│   └── nela_ps_newsdata.csv            full NELA-PS corpus
├── nela_ps_analysis_sample.py          empirical analysis — sample dataset
├── nela_ps_analysis_complete.py        empirical analysis — full dataset
├── nela_ps_model.py                    stochastic topic selection model
├── figures/
│   ├── sample/                         outputs from the sample run
│   └── complete/                       outputs from the full-corpus run
└── session_notes.md                    detailed methodology log
```

---

## Python environment

```bash
python3.11 <script>
```

To verify everything is installed:

```bash
python3.11 -c "import pandas, networkx, sklearn, seaborn, scipy; print('ok')"
```

---

## Running the empirical analysis

### Sample dataset (200 articles, fast)

```bash
python3.11 nela_ps_analysis_sample.py
```

Outputs saved to `figures/sample/`.

### Full dataset

```bash
python3.11 nela_ps_analysis_complete.py
```

Outputs saved to `figures/complete/`.

### What each analysis script produces

| File | Description |
|---|---|
| `degree_dist_aggregate.png` | Histogram of outlet and topic degree |
| `loglog_deg_aggregate.png` | Log-log scatter of outlet degree distribution |
| `biadjacency_aggregate.png` | Outlet × topic heatmap (article count) |
| `temporal_persistence.png` | Jaccard persistence, outlet persistence, topic turnover per window |
| `longitudinal_panel.png` | Mean degree, HHI, assortativity, edge count across all windows |
| `temporal_persistence.csv` | Numeric persistence table |
| `longitudinal_panel.csv` | Numeric longitudinal panel table |

---

## Running the random bipartite graph model

`nela_ps_model.py` accepts a `--dataset` flag that controls which analysis module
and figures directory it uses.

### Against the sample dataset (default)

```bash
python3.11 nela_ps_model.py --dataset sample
```

### Against the full dataset

```bash
python3.11 nela_ps_model.py --dataset complete
```

Figures land in the same `figures/sample/` or `figures/complete/` directory as
the corresponding analysis run.

### Model outputs

| File | Description |
|---|---|
| `model_degree_envelopes.png` | Degree CDF: observed vs model 95 % envelopes |
| `model_metric_comparison.png` | Bar chart of 7 statistics across all 5 model variants |
| `jaccard_per_window.png` | Per-window Jaccard similarity: observed vs synthetic |
| `topic_share_comparison.png` | Topic degree share: observed vs each model |
| `model_comparison_summary.csv` | Numeric model comparison table |

### Grid search (optional)

Set `RUN_GRID_SEARCH = True` inside `nela_ps_model.py` before running. Sweeps
192 (α, β, γ, ε) combinations at 20 runs each — takes several minutes on the
sample, longer on the full corpus. Results saved to `grid_search_results.csv`
and `grid_search_heatmap.png`.

---

## Recommended run order

```bash
# 1. analysis first (builds the observed graphs)
python3.11 nela_ps_analysis_sample.py

# 2. model comparison on the same dataset
python3.11 nela_ps_model.py --dataset sample

# --- repeat for full corpus ---
python3.11 nela_ps_analysis_complete.py
python3.11 nela_ps_model.py --dataset complete
```

---

## Key tuneable parameters

All three scripts share these constants (edit at the top of each file):

| Constant | Default | Meaning |
|---|---|---|
| `TIME_WINDOW` | `"ME"` | Temporal window frequency: `"W"` weekly, `"ME"` monthly, `"QE"` quarterly |
| `N_LDA_TOPICS` | `10` | Number of LDA topics for articles unmatched by keyword rules |
| `MIN_EDGE_WEIGHT` | `1` | Min articles per (outlet, topic, window) to include an edge |

Model parameters (in `nela_ps_model.py`):

| Parameter | Default | Role |
|---|---|---|
| α (alpha) | 1.0 | Popularity — Matthew-effect bias toward globally popular topics |
| β (beta) | 1.0 | Commitment — Polya-urn reinforcement of each outlet's own topic history |
| γ (gamma) | 0.5 | Coordination — amplification by same-network outlets' prior coverage |
| ε (epsilon) | 0.1 | Exploration floor — uniform minimum probability for all topics |
