"""
Pink Slime News Production: Temporal Bipartite Graph Analysis
Dataset: NELA-PS

Constructs a temporal bipartite graph G_t = (Outlets, Topics, E_t) where
edge (o, k) in E_t iff outlet o published at least one article on topic k
within time window t.  Analyses: degree distributions, concentration (HHI /
Gini), bipartite assortativity, and temporal edge persistence.
"""

import re
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from networkx.algorithms import bipartite
from scipy import stats
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────────
DATA_PATH = Path("data/nela_ps_newsdata_sample.csv")
FIGURES_DIR = Path("figures/sample")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── tuneable parameters ────────────────────────────────────────────────────────
TIME_WINDOW = "ME"       # pandas offset: 'W' weekly | 'ME' month-end | 'QE' quarterly

# to_period() uses older aliases on pandas < 2.2; map new aliases to period codes
_PERIOD_ALIAS = {"ME": "M", "QE": "Q", "YE": "Y", "W": "W", "D": "D"}
N_LDA_TOPICS = 10        # number of LDA topics (used when keyword rules don't apply)
MIN_EDGE_WEIGHT = 1      # min articles per (outlet, topic, window) to include edge


# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["date", "source", "title"])
    df["source"] = df["source"].str.strip().str.lower()
    df["text"] = (df["title"].fillna("") + " " + df["content"].fillna("")).str.lower()
    df = df.sort_values("date").reset_index(drop=True)
    print(f"Loaded {len(df):,} articles | "
          f"{df['source'].nunique()} outlets | "
          f"{df['date'].min().date()} – {df['date'].max().date()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  TOPIC EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════
# Pink-slime articles are highly templated; keyword rules capture most of them.
# Articles that don't match any rule fall through to an LDA-assigned topic.

KEYWORD_RULES: list[tuple[str, list[str]]] = [
    ("sports_rankings",    ["rank", "bracket", "tennis", "golf", "swim", "track",
                            "soccer", "basketball", "football", "baseball", "volleyball"]),
    ("campaign_finance",   ["donat", "campaign", "committee", "pac ", "fund", "election",
                            "contribut"]),
    ("salary_compensation",["earn", "salary", "compensat", "paid", "wage", "school",
                            "university", "college", "district"]),
    ("real_estate",        ["sold", "sale", "property", "home", "house", "mortgage",
                            "foreclosure", "deed", "parcel"]),
    ("government_records", ["contract", "permit", "license", "bid", "procurement",
                            "government", "municipal", "county", "city council"]),
    ("business_finance",   ["revenue", "profit", "loss", "quarter", "earnings",
                            "stock", "market", "invest", "fiscal"]),
    ("crime_courts",       ["arrest", "charge", "court", "sentence", "guilty",
                            "verdict", "lawsuit", "indict"]),
    ("health_public",      ["health", "hospital", "covid", "vaccin", "clinic",
                            "medical", "patient", "care"]),
]


def assign_keyword_topic(text: str) -> str | None:
    for topic, keywords in KEYWORD_RULES:
        if any(kw in text for kw in keywords):
            return topic
    return None


def fit_lda(texts: list[str], n_topics: int) -> tuple[list[str], LDA_model := None]:
    """Fits LDA on the residual 'no-match' texts; returns topic label list."""
    vectorizer = TfidfVectorizer(max_features=500, stop_words="english",
                                  min_df=2, max_df=0.9)
    X = vectorizer.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42,
                                     max_iter=20)
    lda.fit(X)
    doc_topics = lda.transform(X).argmax(axis=1)
    labels = [f"lda_topic_{i}" for i in doc_topics]
    # print top words per LDA component for interpretability
    terms = vectorizer.get_feature_names_out()
    print("\nLDA topic top-words (residual articles):")
    for idx, comp in enumerate(lda.components_):
        top = ", ".join(terms[i] for i in comp.argsort()[-8:][::-1])
        print(f"  lda_topic_{idx}: {top}")
    return labels


def extract_topics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["topic"] = df["text"].apply(assign_keyword_topic)

    # LDA for unmatched rows
    unmatched_mask = df["topic"].isna()
    n_unmatched = unmatched_mask.sum()
    if n_unmatched > 0:
        print(f"\n{n_unmatched} articles unmatched by keyword rules → fitting LDA")
        lda_labels = fit_lda(df.loc[unmatched_mask, "text"].tolist(), N_LDA_TOPICS)
        df.loc[unmatched_mask, "topic"] = lda_labels
    else:
        print("All articles matched by keyword rules; LDA not needed.")

    counts = df["topic"].value_counts()
    print("\nTopic distribution:")
    print(counts.to_string())
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3.  TEMPORAL BIPARTITE GRAPH CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

def assign_windows(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    df = df.copy()
    period_freq = _PERIOD_ALIAS.get(freq, freq)
    df["window"] = df["date"].dt.to_period(period_freq)
    return df


def build_snapshot(sub: pd.DataFrame, window_label) -> nx.Graph:
    """
    Build one bipartite snapshot for a single time window.
    Outlet nodes carry bipartite=0; topic nodes carry bipartite=1.
    Edge weight = article count published by outlet on topic in this window.
    """
    G = nx.Graph()
    G.graph["window"] = str(window_label)

    counts = sub.groupby(["source", "topic"]).size().reset_index(name="weight")
    counts = counts[counts["weight"] >= MIN_EDGE_WEIGHT]

    for _, row in counts.iterrows():
        o_node = ("outlet", row["source"])
        t_node = ("topic", row["topic"])
        if not G.has_node(o_node):
            G.add_node(o_node, bipartite=0, kind="outlet", name=row["source"])
        if not G.has_node(t_node):
            G.add_node(t_node, bipartite=1, kind="topic",  name=row["topic"])
        G.add_edge(o_node, t_node, weight=row["weight"])

    return G


def build_temporal_graphs(df: pd.DataFrame
                          ) -> dict[str, nx.Graph]:
    snapshots: dict[str, nx.Graph] = {}
    for window, sub in df.groupby("window"):
        G = build_snapshot(sub, window)
        if G.number_of_edges() > 0:
            snapshots[str(window)] = G
    print(f"\nBuilt {len(snapshots)} temporal snapshots "
          f"({TIME_WINDOW} window)")
    return snapshots


def build_aggregate_graph(df: pd.DataFrame) -> nx.Graph:
    """Aggregate bipartite graph collapsed over all time (for overall measures)."""
    return build_snapshot(df, "ALL")


# ══════════════════════════════════════════════════════════════════════════════
# 4.  ANALYSIS UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def outlet_nodes(G: nx.Graph) -> list:
    return [n for n, d in G.nodes(data=True) if d.get("bipartite") == 0]


def topic_nodes(G: nx.Graph) -> list:
    return [n for n, d in G.nodes(data=True) if d.get("bipartite") == 1]


# ── 4.1  Degree distributions ─────────────────────────────────────────────────

def degree_stats(G: nx.Graph) -> dict:
    outlets = outlet_nodes(G)
    topics  = topic_nodes(G)

    o_deg = [G.degree(n) for n in outlets]  # #topics covered per outlet
    t_deg = [G.degree(n) for n in topics]   # #outlets covering each topic

    def summarise(seq, label):
        a = np.array(seq, dtype=float)
        return {
            f"{label}_n":      len(a),
            f"{label}_mean":   a.mean()  if len(a) else np.nan,
            f"{label}_median": np.median(a) if len(a) else np.nan,
            f"{label}_max":    a.max()   if len(a) else np.nan,
            f"{label}_std":    a.std()   if len(a) else np.nan,
        }

    stats_dict = {}
    stats_dict.update(summarise(o_deg, "outlet_deg"))
    stats_dict.update(summarise(t_deg, "topic_deg"))
    stats_dict["n_outlets"] = len(outlets)
    stats_dict["n_topics"]  = len(topics)
    stats_dict["n_edges"]   = G.number_of_edges()
    return stats_dict


# ── 4.2  Concentration (HHI and Gini) ─────────────────────────────────────────

def hhi(shares: np.ndarray) -> float:
    """Herfindahl–Hirschman Index on a share vector (values must sum to 1)."""
    return float(np.sum(shares ** 2))


def gini(values: np.ndarray) -> float:
    """Gini coefficient of a non-negative array."""
    v = np.sort(np.abs(values))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * (idx * v).sum()) / (n * v.sum()) - (n + 1) / n)


def concentration_stats(G: nx.Graph) -> dict:
    """
    Per-topic HHI: how concentrated is each topic's outlet coverage?
    Per-outlet HHI: how concentrated is each outlet's topic portfolio?
    Returns aggregate (mean) HHI and Gini for both projections.
    """
    outlets = outlet_nodes(G)
    topics  = topic_nodes(G)

    # per-topic HHI (distribution of outlet weights for each topic)
    topic_hhis = []
    for t in topics:
        weights = np.array([G[t][o]["weight"] for o in G.neighbors(t)], dtype=float)
        if weights.sum() > 0:
            topic_hhis.append(hhi(weights / weights.sum()))

    # per-outlet HHI (distribution of topic weights for each outlet)
    outlet_hhis = []
    for o in outlets:
        weights = np.array([G[o][t]["weight"] for t in G.neighbors(o)], dtype=float)
        if weights.sum() > 0:
            outlet_hhis.append(hhi(weights / weights.sum()))

    # Gini on raw degree sequences
    o_deg = np.array([G.degree(o) for o in outlets], dtype=float)
    t_deg = np.array([G.degree(t) for t in topics],  dtype=float)

    return {
        "mean_topic_hhi":   float(np.mean(topic_hhis))  if topic_hhis  else np.nan,
        "mean_outlet_hhi":  float(np.mean(outlet_hhis)) if outlet_hhis else np.nan,
        "outlet_deg_gini":  gini(o_deg),
        "topic_deg_gini":   gini(t_deg),
    }


# ── 4.3  Assortativity ────────────────────────────────────────────────────────

def bipartite_assortativity(G: nx.Graph) -> dict:
    """
    Two complementary measures:
    1. Degree assortativity on the one-mode outlet projection (weighted).
       Do high-degree outlets tend to share topics with other high-degree outlets?
    2. Redundancy coefficient for bipartite graphs: fraction of an outlet's
       neighbours that are themselves neighbours — measures topic-level clustering.
    """
    results = {}

    outlets = outlet_nodes(G)
    topics  = topic_nodes(G)

    # (1) outlet projection assortativity
    if len(outlets) >= 3:
        outlet_proj = bipartite.weighted_projected_graph(G, outlets)
        if outlet_proj.number_of_edges() >= 1:
            try:
                results["outlet_proj_deg_assortativity"] = (
                    nx.degree_assortativity_coefficient(outlet_proj)
                )
            except Exception:
                results["outlet_proj_deg_assortativity"] = np.nan
        else:
            results["outlet_proj_deg_assortativity"] = np.nan
    else:
        results["outlet_proj_deg_assortativity"] = np.nan

    # (2) topic projection assortativity
    if len(topics) >= 3:
        topic_proj = bipartite.weighted_projected_graph(G, topics)
        if topic_proj.number_of_edges() >= 1:
            try:
                results["topic_proj_deg_assortativity"] = (
                    nx.degree_assortativity_coefficient(topic_proj)
                )
            except Exception:
                results["topic_proj_deg_assortativity"] = np.nan
        else:
            results["topic_proj_deg_assortativity"] = np.nan
    else:
        results["topic_proj_deg_assortativity"] = np.nan

    # (3) bipartite clustering / redundancy per outlet
    if len(outlets) > 0:
        bc = bipartite.clustering(G, nodes=outlets)
        vals = [v for v in bc.values() if not np.isnan(v)]
        results["mean_outlet_bipartite_clustering"] = float(np.mean(vals)) if vals else np.nan
    else:
        results["mean_outlet_bipartite_clustering"] = np.nan

    return results


# ── 4.4  Temporal persistence ─────────────────────────────────────────────────

def jaccard_edgesets(G1: nx.Graph, G2: nx.Graph) -> float:
    """Jaccard similarity of the binary edge sets of two bipartite snapshots."""
    e1 = set(frozenset(e) for e in G1.edges())
    e2 = set(frozenset(e) for e in G2.edges())
    inter = len(e1 & e2)
    union = len(e1 | e2)
    return inter / union if union > 0 else 0.0


def outlet_topic_persistence(G1: nx.Graph, G2: nx.Graph) -> float:
    """
    Average, over outlets active in G1, of the fraction of their topic
    edges that survive into G2.  Measures outlet-level behavioural stability.
    """
    outlets1 = set(outlet_nodes(G1))
    outlets2 = set(outlet_nodes(G2))
    shared = outlets1 & outlets2
    if not shared:
        return 0.0
    fracs = []
    for o in shared:
        t1 = set(G1.neighbors(o))
        t2 = set(G2.neighbors(o)) if o in outlets2 else set()
        if t1:
            fracs.append(len(t1 & t2) / len(t1))
    return float(np.mean(fracs)) if fracs else 0.0


def temporal_persistence(snapshots: dict[str, nx.Graph]) -> pd.DataFrame:
    """
    For each consecutive window pair, compute:
      - Jaccard similarity of edge sets
      - Mean outlet-level topic persistence
      - Topic turnover (fraction of topic nodes that are new)
    """
    keys = sorted(snapshots.keys())
    rows = []
    for t1, t2 in zip(keys[:-1], keys[1:]):
        G1, G2 = snapshots[t1], snapshots[t2]
        j = jaccard_edgesets(G1, G2)
        p = outlet_topic_persistence(G1, G2)

        topics1 = set(n for n, d in G1.nodes(data=True) if d.get("bipartite") == 1)
        topics2 = set(n for n, d in G2.nodes(data=True) if d.get("bipartite") == 1)
        new_topics = len(topics2 - topics1) / len(topics2) if topics2 else 0.0

        rows.append({
            "from": t1,
            "to":   t2,
            "jaccard_edge_similarity":     round(j, 4),
            "outlet_topic_persistence":    round(p, 4),
            "topic_turnover_rate":         round(new_topics, 4),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 5.  LONGITUDINAL PANEL (per-window metrics time series)
# ══════════════════════════════════════════════════════════════════════════════

def longitudinal_panel(snapshots: dict[str, nx.Graph]) -> pd.DataFrame:
    rows = []
    for window, G in sorted(snapshots.items()):
        row = {"window": window}
        row.update(degree_stats(G))
        row.update(concentration_stats(G))
        row.update(bipartite_assortativity(G))
        rows.append(row)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 6.  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_degree_distributions(G: nx.Graph, tag: str = "aggregate") -> None:
    outlets = outlet_nodes(G)
    topics  = topic_nodes(G)
    o_deg = sorted([G.degree(n) for n in outlets], reverse=True)
    t_deg = sorted([G.degree(n) for n in topics],  reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Degree Distributions — {tag}", fontweight="bold")

    for ax, deg, label, colour in zip(
        axes,
        [o_deg, t_deg],
        ["Outlet degree (# topics covered)", "Topic degree (# outlets covering)"],
        ["steelblue", "darkorange"],
    ):
        if not deg:
            ax.set_visible(False)
            continue
        bins = max(10, len(set(deg)))
        ax.hist(deg, bins=bins, color=colour, edgecolor="white", alpha=0.85)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        ax.set_title(f"mean={np.mean(deg):.2f}, Gini={gini(np.array(deg, float)):.3f}")

    plt.tight_layout()
    out = FIGURES_DIR / f"degree_dist_{tag}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  saved → {out}")


def plot_log_log_degree(G: nx.Graph, tag: str = "aggregate") -> None:
    outlets = outlet_nodes(G)
    o_deg = [G.degree(n) for n in outlets]
    if not o_deg:
        return

    from collections import Counter
    cnt = Counter(o_deg)
    ks = np.array(sorted(cnt))
    ps = np.array([cnt[k] for k in ks], dtype=float) / sum(cnt.values())

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(ks, ps, s=20, color="steelblue", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Degree k (log)"); ax.set_ylabel("P(k) (log)")
    ax.set_title(f"Outlet degree — log-log ({tag})")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIGURES_DIR / f"loglog_deg_{tag}.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"  saved → {out}")


def plot_persistence_over_time(persist_df: pd.DataFrame) -> None:
    if persist_df.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Temporal Persistence of Bipartite Graph", fontweight="bold")

    metrics = [
        ("jaccard_edge_similarity",   "Jaccard edge similarity", "steelblue"),
        ("outlet_topic_persistence",  "Outlet topic persistence", "darkorange"),
        ("topic_turnover_rate",       "Topic turnover rate",      "firebrick"),
    ]
    xticks = range(len(persist_df))
    for ax, (col, ylabel, colour) in zip(axes, metrics):
        ax.plot(xticks, persist_df[col], marker="o", color=colour, linewidth=1.5)
        ax.axhline(persist_df[col].mean(), linestyle="--", color="grey", alpha=0.6,
                   label=f"mean={persist_df[col].mean():.3f}")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[-1].set_xticks(xticks)
    axes[-1].set_xticklabels(persist_df["from"], rotation=45, ha="right", fontsize=7)
    axes[-1].set_xlabel("Window transition")
    plt.tight_layout()
    out = FIGURES_DIR / "temporal_persistence.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"  saved → {out}")


def plot_longitudinal_panel(panel_df: pd.DataFrame) -> None:
    cols = [
        ("outlet_deg_mean",               "Mean outlet degree"),
        ("mean_outlet_hhi",               "Mean outlet HHI (topic concentration)"),
        ("outlet_proj_deg_assortativity", "Outlet projection assortativity"),
        ("n_edges",                        "# edges"),
    ]
    cols = [(c, l) for c, l in cols if c in panel_df.columns]
    if not cols:
        return

    fig, axes = plt.subplots(len(cols), 1, figsize=(10, 3 * len(cols)), sharex=True)
    if len(cols) == 1:
        axes = [axes]
    fig.suptitle("Longitudinal Panel Metrics", fontweight="bold")

    xticks = range(len(panel_df))
    for ax, (col, label) in zip(axes, cols):
        ax.plot(xticks, panel_df[col], marker="o", linewidth=1.5)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[-1].set_xticks(xticks)
    axes[-1].set_xticklabels(panel_df["window"], rotation=45, ha="right", fontsize=7)
    axes[-1].set_xlabel("Window")
    plt.tight_layout()
    out = FIGURES_DIR / "longitudinal_panel.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"  saved → {out}")


def plot_biadjacency_heatmap(G: nx.Graph, tag: str = "aggregate",
                              max_outlets: int = 40, max_topics: int = 10) -> None:
    """Heatmap of the biadjacency matrix (outlet × topic, colour = article count)."""
    outlets = sorted(outlet_nodes(G), key=lambda n: -G.degree(n))[:max_outlets]
    topics  = sorted(topic_nodes(G),  key=lambda n: -G.degree(n))[:max_topics]

    matrix = np.zeros((len(outlets), len(topics)))
    for i, o in enumerate(outlets):
        for j, t in enumerate(topics):
            if G.has_edge(o, t):
                matrix[i, j] = G[o][t]["weight"]

    fig, ax = plt.subplots(figsize=(max(8, len(topics) * 1.2),
                                    max(6, len(outlets) * 0.25)))
    sns.heatmap(matrix,
                xticklabels=[n[1] for n in topics],
                yticklabels=[n[1] for n in outlets],
                annot=False, cmap="YlOrRd", linewidths=0.2, ax=ax)
    ax.set_title(f"Biadjacency matrix (outlet × topic) — {tag}", fontweight="bold")
    ax.set_xlabel("Topic"); ax.set_ylabel("Outlet")
    plt.tight_layout()
    out = FIGURES_DIR / f"biadjacency_{tag}.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"  saved → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 65)
    print("  NELA-PS: Temporal Bipartite Graph Analysis")
    print("=" * 65)

    # ── load & preprocess ──────────────────────────────────────────────────
    df = load_data(DATA_PATH)

    # ── topic extraction ───────────────────────────────────────────────────
    print("\n[1] Topic extraction")
    df = extract_topics(df)

    # ── temporal windowing ─────────────────────────────────────────────────
    print(f"\n[2] Assigning time windows (freq='{TIME_WINDOW}')")
    df = assign_windows(df, TIME_WINDOW)
    print(f"    {df['window'].nunique()} unique windows")

    # ── build graphs ────────────────────────────────────────────────────────
    print("\n[3] Building bipartite graphs")
    snapshots = build_temporal_graphs(df)
    G_agg     = build_aggregate_graph(df)
    print(f"    Aggregate graph: {G_agg.number_of_nodes()} nodes, "
          f"{G_agg.number_of_edges()} edges")

    # ── degree analysis ─────────────────────────────────────────────────────
    print("\n[4] Degree statistics (aggregate)")
    deg_s = degree_stats(G_agg)
    for k, v in deg_s.items():
        print(f"    {k:<35} {v}")

    # ── concentration ───────────────────────────────────────────────────────
    print("\n[5] Concentration (aggregate)")
    conc = concentration_stats(G_agg)
    for k, v in conc.items():
        print(f"    {k:<35} {v:.4f}")

    # ── assortativity ────────────────────────────────────────────────────────
    print("\n[6] Assortativity (aggregate)")
    assort = bipartite_assortativity(G_agg)
    for k, v in assort.items():
        print(f"    {k:<40} {v:.4f}" if not np.isnan(v) else
              f"    {k:<40} NaN  (insufficient data)")

    # ── temporal persistence ─────────────────────────────────────────────────
    print("\n[7] Temporal persistence")
    persist_df = temporal_persistence(snapshots)
    print(persist_df.to_string(index=False))

    # ── longitudinal panel ────────────────────────────────────────────────────
    print("\n[8] Longitudinal panel")
    panel_df = longitudinal_panel(snapshots)
    print(panel_df[["window", "n_outlets", "n_topics", "n_edges",
                     "outlet_deg_mean", "mean_outlet_hhi",
                     "outlet_proj_deg_assortativity"]].to_string(index=False))

    # ── visualisations ────────────────────────────────────────────────────────
    print("\n[9] Generating figures →", FIGURES_DIR)
    plot_degree_distributions(G_agg, tag="aggregate")
    plot_log_log_degree(G_agg, tag="aggregate")
    plot_biadjacency_heatmap(G_agg, tag="aggregate")
    plot_persistence_over_time(persist_df)
    plot_longitudinal_panel(panel_df)

    # ── save tables ───────────────────────────────────────────────────────────
    persist_df.to_csv(FIGURES_DIR / "temporal_persistence.csv", index=False)
    panel_df.to_csv(FIGURES_DIR / "longitudinal_panel.csv", index=False)
    print("\nAll outputs saved.")
    print("=" * 65)


if __name__ == "__main__":
    main()
