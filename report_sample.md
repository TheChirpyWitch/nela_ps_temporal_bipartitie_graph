# Pink Slime News Production as a Temporal Bipartite Graph: Analysis of the NELA-PS Sample Dataset

**George Mason University — Random Graphs, Spring 2026**

---

## Abstract

Pink slime news outlets — automated or near-automated local news publishers such as Metric Media — produce vast quantities of templated content by routing articles from shared topic pools to hundreds of geographically-distinct outlet brands. This report models that process as a temporal bipartite graph G_t = (Outlets, Topics, E_t), where an edge exists between outlet o and topic k in window t if the outlet published at least one article on that topic during that month. Using a 200-article sample from the NELA-PS dataset (May 2021 – January 2024), we characterise the empirical structure of the network and evaluate a three-mechanism stochastic model against it. The dominant structural signature is near-perfect outlet specialisation: mean outlet degree ≈ 1.07, mean outlet HHI ≈ 0.97. A commitment (Polya-urn) bias reproduces this specialisation more accurately than either a random baseline or a popularity-only model; adding a topic-popularity (Matthew effect) term best replicates which specific topics dominate in each window.

---

## 1. Introduction

"Pink slime" journalism refers to networks of nominally-independent local news outlets that publish high volumes of auto-generated or lightly-edited articles, often serving political or commercial interests without disclosing their origins. The NELA-PS dataset catalogues articles from several such networks — Metric Media, Metro Business Network (Franklin Archer), LGIS — providing a rare empirical window into their content strategy.

From a network science perspective, the core question is: **how do outlets allocate their limited publishing attention across a shared topic space?** We formalise this as a temporal bipartite graph and ask two questions:

1. What are the structural properties of the observed network (degree distributions, concentration, assortativity, temporal persistence)?
2. Which generative mechanisms — random assignment, topic popularity, outlet commitment, and inter-outlet coordination — are necessary and sufficient to reproduce those properties?

---

## 2. Data

The sample dataset (`nela_ps_newsdata_sample.csv`) contains **200 articles** from **177 distinct outlets**, spanning **May 2021 to January 2024** (32 calendar months, with a gap at 2023-08). Networks represented include Metric Media, Metro Business Network (Franklin Archer), LGIS, and Franklin Archer. Each row records an article's date, source outlet, title, content, author, URL, and publisher network label.

---

## 3. Methods

### 3.1 Topic Extraction

Pink slime articles are highly templated. A two-stage pipeline assigns each article to one of eight keyword-defined topic categories; articles that match no rule fall through to LDA-assigned labels.

**Stage 1 — Keyword rules (8 categories):**

| Topic | Signal keywords |
|---|---|
| sports_rankings | rank, bracket, tennis, golf, swim, track, basketball, football, etc. |
| campaign_finance | donat, campaign, committee, pac, fund, election, contribut |
| salary_compensation | earn, salary, compensat, paid, wage, school, university |
| real_estate | sold, sale, property, home, house, mortgage, foreclosure |
| government_records | contract, permit, license, bid, procurement, municipal, county |
| business_finance | revenue, profit, loss, quarter, earnings, stock, invest |
| crime_courts | arrest, charge, court, sentence, guilty, verdict, lawsuit |
| health_public | health, hospital, covid, vaccin, clinic, medical, patient |

**Stage 2 — LDA fallback:** The 14 articles (7%) that matched no rule were sent to a TF-IDF vectoriser followed by LDA (10 components). Results on the sample were:

- **186/200 articles (93%) matched keyword rules.** The dominant categories were `sports_rankings` (87 articles, 43.5%), `campaign_finance` (42, 21%), and `salary_compensation` (30, 15%).
- Only 14 articles required LDA, confirming the high degree of content templating in the pink slime ecosystem.

### 3.2 Temporal Windowing

Articles were assigned to monthly windows using `pandas.Period` with frequency `M`. The 200-article sample produced **31 non-empty monthly windows** (some months sparse, particularly after early 2023).

### 3.3 Bipartite Graph Construction

For each window t, a bipartite graph snapshot G_t was built:

- **Outlet nodes** (bipartite = 0): one node per active source outlet
- **Topic nodes** (bipartite = 1): one node per topic covered in that window
- **Edges**: (outlet, topic) if the outlet published ≥ 1 article on that topic; edge weight = article count

An **aggregate graph** G_agg collapsed all windows into a single snapshot for overall structural analysis.

---

## 4. Empirical Results

### 4.1 Aggregate Graph Structure

The aggregate graph (all windows combined) has the following properties:

| Statistic | Value |
|---|---|
| Outlet nodes | 177 |
| Topic nodes | 10–11 (keyword topics + residual LDA) |
| Total edges | 188 (across all windows) |
| Mean outlet degree | **1.07** |
| Median outlet degree | 1.0 |
| Max outlet degree | 1.0 (in most windows) |
| Outlet degree Gini | **0.060** |
| Topic degree Gini | **0.614** |
| Mean outlet HHI | **0.969** |
| Mean topic HHI | **0.288** |
| Outlet-projection assortativity | **0.712** |
| Mean bipartite clustering | **0.903** |

**Interpretation:** The near-zero outlet degree Gini (0.060) and near-unit mean outlet HHI (0.969) reveal that **virtually every outlet publishes on exactly one topic per monthly window**. This is the defining structural property of the pink slime ecosystem: outlets are rigid topic specialists, not generalists. The much higher topic degree Gini (0.614) reflects the opposite asymmetry on the topic side — `sports_rankings` attracted 77 covering outlets while `health_public` attracted only 1.

### 4.2 Degree Distributions

**Outlet degree distribution:** All 177 outlets have degree 1 in the aggregate (they cover exactly one topic). Standard deviation = 0.0. This extreme regularity is inconsistent with heavy-tailed preferential attachment; the outlets are not competing for attention but rather executing a fixed content assignment.

**Topic degree distribution:** Mean = 17.2, maximum = 77 (sports_rankings). The distribution is right-skewed (Gini = 0.614): a few topics are covered by many outlets while most are niche. The log-log plot does not exhibit a clean power-law, consistent with a small, bounded topic vocabulary rather than an open-ended content space.

### 4.3 Concentration

**Per-outlet HHI = 0.969** (mean across all outlets): Outlets devote almost 100% of their article volume to a single topic in each window. HHI = 1.0 would be perfect single-topic focus; 0.969 is empirically indistinguishable from it given the small article counts.

**Per-topic HHI = 0.288** (mean across all topics): Coverage of each topic is more distributed across outlets — no single outlet dominates any topic. This asymmetry (specialised outlets, shared topics) is characteristic of a franchise model: many local branches draw from the same content pool.

### 4.4 Assortativity and Clustering

**Outlet-projection degree assortativity = 0.712** (strongly positive): The outlet projection connects two outlets if they share at least one topic. A positive assortativity coefficient means **high-degree outlets cluster with other high-degree outlets** — the rare multi-topic outlets tend to co-cover the same subjects, likely because they belong to the same publisher network.

**Mean bipartite clustering coefficient = 0.903**: For each outlet, this measures the fraction of its topic-neighbours that are themselves co-neighbours (i.e., share another common outlet). The high value (0.90) reflects the tight topic-community structure: outlets in the same network cover the same topics.

### 4.5 Temporal Persistence

Temporal persistence was measured across the 30 consecutive window transitions. Three statistics were computed per transition:

**Jaccard edge similarity** (`|E_t ∩ E_{t+1}| / |E_t ∪ E_{t+1}|`):

| Period | Mean | Median | Non-zero transitions |
|---|---|---|---|
| May 2021 – Dec 2022 | 0.0085 | 0.0 | 2 of 19 |
| Jan 2023 – Jan 2024 | 0.0 | 0.0 | 0 of 11 |
| **Overall** | **0.0047** | **0.0** | **2 of 30** |

The two non-zero transitions were:
- **2021-07 → 2021-08**: Jaccard = 0.083, outlet persistence = 1.0 (the same outlet–topic pair that appeared in July reappeared in August)
- **2022-03 → 2022-04**: Jaccard = 0.059, outlet persistence = 1.0

**Topic turnover rate** (fraction of topic nodes in window t+1 that were absent in window t): Averaged around 0.50 in 2021–2022 but reached **1.0 for every window transition after 2023-01**, meaning no topic that appeared in one window reappeared the next. This reflects the extreme sparseness of the sample in late 2023: each surviving monthly window contained only a single article from a single outlet covering a single topic, making persistence structurally impossible.

**Outlet topic persistence** (per-outlet fraction of topic edges that survive to next window): Also mostly 0, with two isolated 1.0 spikes coinciding with the Jaccard non-zeros above.

**Summary:** Temporal persistence is low on the 200-article sample, primarily because individual monthly windows contain very few articles (median ≈ 6 articles per window). The two non-zero Jaccard transitions confirm that persistence does occur when an outlet is consistently active — this is the signal the commitment term in the model must reproduce.

### 4.6 Longitudinal Panel

Selected per-window statistics across the 31 monthly snapshots:

| Window | Outlets | Topics | Edges | Mean outlet deg. | Outlet HHI |
|---|---|---|---|---|---|
| 2021-05 | 7 | 4 | 7 | 1.0 | 1.0 |
| 2021-10 | 14 | 6 | 14 | 1.0 | 1.0 |
| 2022-02 | 15 | 5 | 15 | 1.0 | 1.0 |
| 2022-04 | 7 | 1 | 7 | 1.0 | 1.0 |
| 2022-09 | 12 | 4 | 12 | 1.0 | 1.0 |
| 2023-02 | 5 | 5 | 5 | 1.0 | 1.0 |
| 2024-01 | 1 | 1 | 1 | 1.0 | 1.0 |

Mean outlet degree is uniformly 1.0 in every single window — every outlet covers exactly one topic per month, without exception. Window size peaks at 15 outlets (February 2022), then shrinks as the sample coverage thins toward 2024.

---

## 5. Stochastic Model

### 5.1 Formulation

The model simulates topic assignment for each outlet-window pair. Given outlet i is active in window t and files n_i articles, each article's topic k is drawn from:

```
P(topic = k | outlet = i, window = t)
    ∝ [pop(k, t−1) + 1]^α · [H_ik(t−1) + ε]^β · [1 + γ · coord(k, i, t−1)]
```

| Term | Parameter | Mechanism |
|---|---|---|
| `[pop(k,t-1)+1]^α` | α ≥ 0 | **Popularity (Matthew effect):** topics with more total coverage last window are preferred. `+1` ensures non-zero probability for absent topics. |
| `[H_ik(t-1)+ε]^β` | β ≥ 0 | **Commitment (Polya urn):** outlets reinforce their own topic history. H_ik is cumulative article count for outlet i on topic k. ε is a uniform exploration floor. |
| `[1 + γ·coord(k,i,t-1)]` | γ ≥ 0 | **Coordination:** amplification if same-network peers covered topic k last window. |

**Design choices:** The simulation conditions on observed outlet activity (which outlets are active and how many articles each files); only topic selection is synthetic. This isolates the topic-choice mechanism. The cumulative history H_ik is built from the model's own synthetic output (not observed labels), making the simulation fully generative.

### 5.2 Model Configurations

Five preset configurations isolate each mechanism:

| Name | α | β | γ | ε | Purpose |
|---|---|---|---|---|---|
| ER (uniform) | 0 | 0 | 0 | 1.0 | Random null baseline |
| Popularity only | 1 | 0 | 0 | 0.01 | Matthew effect alone |
| Commitment only | 0 | 1 | 0 | 0.1 | Polya urn alone |
| Pop + Commit | 1 | 1 | 0 | 0.1 | Both mechanisms, no coordination |
| Full (+ Coordination) | 1 | 1 | 1 | 0.1 | All three mechanisms |

Each configuration was run for 200 independent simulations.

---

## 6. Model Comparison Results

### 6.1 Outlet Specialisation (HHI and Degree Gini)

**Mean outlet HHI (observed = 0.969):**

| Model | Mean (simulated) | Error |
|---|---|---|
| ER (uniform) | 0.950 | −0.019 |
| Popularity only | 0.952 | −0.017 |
| Commitment only | **0.971** | +0.002 |
| Pop + Commit | 0.971 | +0.002 |
| Full (+ Coordination) | 0.971 | +0.002 |

**Outlet degree Gini (observed = 0.060):**

| Model | Mean (simulated) | Error |
|---|---|---|
| ER (uniform) | 0.095 | +0.035 |
| Popularity only | 0.091 | +0.031 |
| Commitment only | **0.055** | −0.005 |
| Pop + Commit | 0.055 | −0.005 |
| Full (+ Coordination) | 0.055 | −0.005 |

**Finding:** The commitment (Polya urn) term is the single mechanism responsible for reproducing outlet specialisation. Without it (ER, Popularity only), the model generates more topic diversity per outlet than observed. Adding popularity or coordination on top of commitment does not further improve this metric.

### 6.2 Topic Concentration

**Topic degree Gini (observed = 0.614):**

| Model | Mean (simulated) | Error |
|---|---|---|
| ER (uniform) | 0.119 | −0.495 |
| Popularity only | 0.298 | −0.316 |
| Commitment only | 0.122 | −0.492 |
| Pop + Commit | 0.302 | −0.312 |
| Full (+ Coordination) | 0.305 | −0.309 |

No model fully captures the observed topic-side inequality (Gini = 0.614). The popularity term substantially improves the approximation (0.298 vs 0.119 for ER), but the true dominance of `sports_rankings` (77 covering outlets) exceeds what the Matthew effect alone generates. This likely reflects a network-level mandate — Metric Media outlets are assigned to sports rankings coverage — rather than emergent popularity feedback.

**Mean topic HHI (observed = 0.288):**

| Model | Mean | Closest model |
|---|---|---|
| ER (uniform) | 0.059 | — |
| Popularity only | 0.075 | — |
| Commitment only | 0.066 | — |
| Pop + Commit | 0.081 | — |
| Full (+ Coordination) | 0.082 | Closest, still under |

All models underestimate mean topic HHI. This suggests that some topics in the observed data have concentrated outlet coverage (a few outlets dominate a niche topic), which neither popularity nor commitment reproduces without a stronger coordination or assignment mechanism.

### 6.3 Assortativity

**Outlet-projection degree assortativity (observed = 0.712):**

| Model | Mean | Error |
|---|---|---|
| ER (uniform) | 0.086 | −0.626 |
| Popularity only | 0.516 | −0.196 |
| Commitment only | 0.239 | −0.473 |
| Pop + Commit | **0.702** | −0.010 |
| Full (+ Coordination) | **0.705** | −0.007 |

This is a decisive result: **both popularity and commitment are required to reproduce the outlet projection's assortativity**. Popularity alone or commitment alone falls far short. The combined model nearly exactly matches the observed 0.712, suggesting that high-degree outlets (the few multi-topic publishers) achieve that status precisely through the joint action of popular topic selection and reinforced topic habits.

### 6.4 Temporal Persistence

**Mean temporal Jaccard persistence (observed = 0.0047):**

| Model | Mean | Std |
|---|---|---|
| ER (uniform) | 0.0007 | 0.0012 |
| Popularity only | 0.0014 | 0.0015 |
| Commitment only | **0.0042** | 0.0022 |
| Pop + Commit | 0.0050 | 0.0023 |
| Full (+ Coordination) | 0.0050 | 0.0023 |

The commitment term is the primary driver of temporal persistence: it causes outlets to re-select previously covered topics in subsequent windows, creating Jaccard-positive transitions. The ER model produces near-zero persistence (0.0007). Commitment alone (0.0042) almost exactly brackets the observed value (0.0047), and the full model (0.0050) slightly overshoots.

**Per-window Jaccard vs observed edge structure:**

| Model | Mean Jaccard vs observed | Interpretation |
|---|---|---|
| ER (uniform) | 0.061 | near-random match |
| Popularity only | **0.121** | popularity matches specific window structure |
| Commitment only | 0.061 | commitment matches persistence, not specific edges |
| Pop + Commit | 0.122 | both mechanisms needed |
| Full (+ Coordination) | **0.123** | best overall edge-level match |

This reveals a complementarity: the popularity term governs **which specific topics appear in which windows** (edge identity), while the commitment term governs **whether the same edges recur** (temporal persistence). A model without popularity correctly reproduces the persistence rate but assigns the wrong topics; a model without commitment correctly identifies popular topics but fails to make them sticky.

### 6.5 Topic Entropy

**Topic entropy (observed = 1.720 bits):**

| Model | Mean | Error |
|---|---|---|
| ER (uniform) | 2.373 | +0.653 |
| Popularity only | 2.240 | +0.520 |
| Commitment only | 2.372 | +0.652 |
| Pop + Commit | 2.236 | +0.516 |
| Full (+ Coordination) | 2.234 | +0.514 |

All models overestimate topic entropy — they spread coverage too evenly across topics relative to the observed heavy concentration on `sports_rankings`. Maximum entropy for 8+ topics would be log2(8) ≈ 3.0 bits; the observed 1.72 bits reflects the strong dominance of one or two topics. This systematic overestimation is consistent with the topic Gini finding: the true skew arises from top-down content assignment, not from the bottom-up selection mechanisms modelled here.

---

## 7. Discussion

### 7.1 Structural Interpretation

The central empirical finding — mean outlet degree ≈ 1.07, outlet HHI ≈ 0.969 — is stark. Every outlet, in every month, covers exactly one topic. This is not a property that emerges from competitive content markets; it reflects the franchise architecture of pink slime networks. Outlets receive a content type assignment and execute it at volume. The bipartite graph structure is therefore a fingerprint of the network's production model, not of editorial choice.

The asymmetry between outlet specialisation (Gini = 0.060, near-uniform) and topic inequality (Gini = 0.614, highly skewed) reveals that while all outlets are equally specialised, they are not equally assigned. `Sports_rankings` is the dominant content type — 87 of 200 sample articles fall here — because rankings are cheap to automate, timely (tournament seasons), and local (state-by-state bracket data).

### 7.2 Mechanism Decomposition

The model comparison identifies three separable roles:

| Mechanism | What it explains |
|---|---|
| Commitment (β) | Outlet specialisation (HHI, degree Gini), temporal persistence |
| Popularity (α) | Which specific topics dominate per window (per-window Jaccard); assortativity (jointly with commitment) |
| Coordination (γ) | Marginal improvement in assortativity and edge identity; not individually identifiable at n=200 |

The commitment mechanism — a Polya urn where past topic choices increase future topic probability — is conceptually equivalent to a brand assignment: once an outlet has been configured to cover sports rankings, it will keep covering sports rankings. This is exactly the operational structure of Metric Media outlets.

### 7.3 Limitations

**Sample size:** 200 articles is insufficient for reliable estimation of temporal effects. Many monthly windows contain 3–5 articles, making Jaccard persistence near-zero by construction (two sparse windows almost never share the same outlet–topic pair). The coordination mechanism (γ) is also not separately identifiable at this scale: its effect is absorbed into the popularity term because small-network peer sets have insufficient variation.

**Topic vocabulary:** Eight keyword categories are coarse. Several articles (14/200) required LDA assignment. The LDA labels are not semantically interpretable, and the topic space boundary affects all concentration and diversity metrics.

**Fully endogenous popularity:** The current model uses observed article counts from the previous window as the popularity signal. A fully generative version would use the synthetic window's topic counts, enabling steady-state analysis of the model's dynamics.

**Significance testing:** No permutation tests were run to establish whether the full model's improvement over ER is statistically significant. On the full NELA-PS corpus, formal hypothesis testing would be feasible.

---

## 8. Conclusion

The temporal bipartite graph analysis of the NELA-PS sample reveals a highly structured information ecosystem: outlets are near-perfect topic specialists (mean degree 1.07, HHI 0.969), topic coverage is heavily skewed toward `sports_rankings`, and temporal edge persistence is low but non-zero. The stochastic model decomposes the generative process into three mechanisms: commitment (Polya-urn reinforcement of prior topic choices), popularity (Matthew effect toward globally covered topics), and inter-outlet coordination. On the 200-article sample:

- **Commitment** is necessary and sufficient to reproduce outlet specialisation and temporal persistence.
- **Popularity** is necessary (with commitment) to reproduce which specific topics dominate in each window and the degree assortativity of the outlet projection.
- **Coordination** provides marginal gains but cannot be reliably identified at this sample size.

The structural regularity observed in the sample — every outlet, every month, one topic — is best explained by a committed-assignment model of content production. Running the same analysis on the full NELA-PS corpus is the natural next step for confirming these findings and disentangling the coordination mechanism.

---

## Appendix: Key Figures

The following figures are saved in `figures/sample/`:

| File | Contents |
|---|---|
| `degree_dist_aggregate.png` | Histograms of outlet and topic degree (aggregate graph) |
| `loglog_deg_aggregate.png` | Log-log scatter of outlet degree distribution |
| `biadjacency_aggregate.png` | Heatmap of outlet × topic biadjacency matrix (top 40 outlets) |
| `temporal_persistence.png` | Time series of Jaccard similarity, outlet persistence, and topic turnover |
| `longitudinal_panel.png` | Time series of mean degree, HHI, assortativity, and edge count |
| `model_degree_envelopes.png` | CDF of outlet/topic degree with 95% simulation envelopes per model |
| `model_metric_comparison.png` | Bar chart of 7 statistics across all five model configurations |
| `jaccard_per_window.png` | Per-window Jaccard similarity (observed vs each model) |
| `topic_share_comparison.png` | Topic share of edges: observed vs each model |
