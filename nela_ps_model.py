"""
Pink Slime News: Stochastic Topic Selection Model
Dataset: NELA-PS

Three-mechanism generative model for outlet attention allocation.
For each outlet i active in window t with n_i article slots:

    P(topic=k | i,t) ∝ [pop(k,t-1)+1]^α · [H_ik(t-1)+ε]^β · [1+γ·coord(k,i,t-1)]

  α  (popularity)  — Matthew-effect bias toward globally popular topics
  β  (commitment)  — Polya-urn reinforcement of outlet's own topic history
  γ  (coordination)— amplification by same-network outlets' prior coverage
  ε  (exploration) — uniform floor ensuring non-zero probability for all topics

Simulation conditions on OBSERVED outlet activity (which outlets are active,
how many slots each has) and models only the topic selection mechanism.
Generates synthetic bipartite graphs and compares them to the observed network
using degree distributions, concentration, assortativity, and persistence.
"""

import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# Import shared infrastructure from the analysis module
sys.path.insert(0, str(Path(__file__).parent))
from nela_ps_analysis_sample import (
    DATA_PATH, FIGURES_DIR, TIME_WINDOW,
    load_data, extract_topics, assign_windows,
    build_aggregate_graph, build_temporal_graphs,
    outlet_nodes, topic_nodes,
    degree_stats, concentration_stats, bipartite_assortativity,
    temporal_persistence, jaccard_edgesets, gini, hhi,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  MODEL PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModelParams:
    alpha: float = 1.0    # popularity exponent
    beta: float  = 1.0    # commitment exponent
    gamma: float = 0.5    # coordination weight
    epsilon: float = 0.1  # exploration floor (added to every history entry)

    def label(self) -> str:
        return f"α={self.alpha} β={self.beta} γ={self.gamma} ε={self.epsilon}"


# Named preset configurations used in comparison
PRESET_PARAMS = {
    "ER (uniform)":          ModelParams(alpha=0.0, beta=0.0, gamma=0.0, epsilon=1.0),
    "Popularity only":       ModelParams(alpha=1.0, beta=0.0, gamma=0.0, epsilon=0.01),
    "Commitment only":       ModelParams(alpha=0.0, beta=1.0, gamma=0.0, epsilon=0.1),
    "Pop + Commit":          ModelParams(alpha=1.0, beta=1.0, gamma=0.0, epsilon=0.1),
    "Full (+ Coordination)": ModelParams(alpha=1.0, beta=1.0, gamma=1.0, epsilon=0.1),
}


# ══════════════════════════════════════════════════════════════════════════════
# 2.  PRE-COMPUTATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def build_coordination_network(df: pd.DataFrame) -> dict[str, set[str]]:
    """
    Returns outlet -> set of co-network outlets (same 'network' column value).
    These are the "coordination neighbours" in the model.
    """
    coord: dict[str, set[str]] = defaultdict(set)
    net_col = "network" if "network" in df.columns else None
    if net_col is None:
        return coord
    for net, grp in df.dropna(subset=[net_col]).groupby(net_col):
        members = set(grp["source"].unique())
        for o in members:
            coord[o] |= (members - {o})
    return dict(coord)


def topic_popularity(window_df: pd.DataFrame) -> dict[str, float]:
    """Article count per topic in a single window DataFrame."""
    return window_df.groupby("topic").size().to_dict()


def cumulative_history(df_before: pd.DataFrame) -> dict[str, dict[str, float]]:
    """
    Cumulative article counts per (outlet, topic) from all rows in df_before.
    Returns hist[outlet][topic] = count.
    """
    hist: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for _, row in df_before.iterrows():
        hist[row["source"]][row["topic"]] += 1.0
    return hist


# ══════════════════════════════════════════════════════════════════════════════
# 3.  CORE PROBABILITY FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def selection_probs(
    outlet: str,
    topics: list[str],
    pop: dict[str, float],
    hist: dict[str, dict[str, float]],
    coord_net: dict[str, set[str]],
    prev_G: nx.Graph | None,
    params: ModelParams,
) -> np.ndarray:
    """
    Compute the normalised probability vector over all topics for one outlet.

    Each topic k scores:
        f_k = (pop(k)+1)^α · (hist[outlet][k]+ε)^β · (1+γ·coord_frac(k))

    coord_frac(k) = fraction of outlet's network neighbours that covered topic k
                    in the previous window's synthetic graph.
    """
    alpha, beta, gamma, eps = params.alpha, params.beta, params.gamma, params.epsilon
    neighbors = coord_net.get(outlet, set())

    scores = np.empty(len(topics))
    for j, k in enumerate(topics):
        p_factor = (pop.get(k, 0.0) + 1.0) ** alpha
        h_factor = (hist.get(outlet, {}).get(k, 0.0) + eps) ** beta

        c_frac = 0.0
        if gamma > 0 and prev_G is not None and neighbors:
            t_node = ("topic", k)
            covered = sum(
                1 for n in neighbors
                if prev_G.has_edge(("outlet", n), t_node)
            )
            c_frac = covered / len(neighbors)
        c_factor = 1.0 + gamma * c_frac

        scores[j] = p_factor * h_factor * c_factor

    total = scores.sum()
    if total == 0.0:
        return np.ones(len(topics)) / len(topics)
    return scores / total


# ══════════════════════════════════════════════════════════════════════════════
# 4.  SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

def _assignments_to_graph(assignments: dict[str, list[str]], window_label) -> nx.Graph:
    """Convert {outlet: [topic, ...]} to a bipartite nx.Graph."""
    G = nx.Graph()
    G.graph["window"] = str(window_label)
    for outlet, chosen_topics in assignments.items():
        o_node = ("outlet", outlet)
        if not G.has_node(o_node):
            G.add_node(o_node, bipartite=0, kind="outlet", name=outlet)
        for k in chosen_topics:
            t_node = ("topic", k)
            if not G.has_node(t_node):
                G.add_node(t_node, bipartite=1, kind="topic", name=k)
            if G.has_edge(o_node, t_node):
                G[o_node][t_node]["weight"] += 1
            else:
                G.add_edge(o_node, t_node, weight=1)
    return G


def simulate_one_run(
    df: pd.DataFrame,
    params: ModelParams,
    rng: np.random.Generator,
) -> dict[str, nx.Graph]:
    """
    One full simulation of the model across all time windows.

    Conditions on observed outlet activity (who is active, how many articles)
    and draws synthetic topic assignments using the stochastic model.
    History is seeded at zero and built from SYNTHETIC assignments, not observed.
    """
    windows = sorted(df["window"].unique(), key=str)
    topics_universe = sorted(df["topic"].unique())
    coord_net = build_coordination_network(df)

    # synthetic cumulative history, updated each window
    syn_hist: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    snapshots: dict[str, nx.Graph] = {}
    prev_G: nx.Graph | None = None

    for t_idx, window in enumerate(windows):
        window_df = df[df["window"] == window]

        # popularity from previous observed window (used as external signal)
        if t_idx > 0:
            prev_window = windows[t_idx - 1]
            pop = topic_popularity(df[df["window"] == prev_window])
        else:
            pop = {k: 1.0 for k in topics_universe}

        # observed slot counts (who is active and how many articles they filed)
        slot_counts = window_df.groupby("source").size().to_dict()

        assignments: dict[str, list[str]] = {}
        for outlet, n_slots in slot_counts.items():
            probs = selection_probs(
                outlet, topics_universe, pop, syn_hist, coord_net, prev_G, params
            )
            chosen = rng.choice(topics_universe, size=n_slots, p=probs).tolist()
            assignments[outlet] = chosen

        G_t = _assignments_to_graph(assignments, window)
        snapshots[str(window)] = G_t
        prev_G = G_t

        # update synthetic history
        for outlet, chosen_topics in assignments.items():
            for k in chosen_topics:
                syn_hist[outlet][k] += 1.0

    return snapshots


def run_simulations(
    df: pd.DataFrame,
    params: ModelParams,
    n_runs: int = 200,
    seed: int = 42,
) -> list[dict[str, nx.Graph]]:
    rng = np.random.default_rng(seed)
    return [simulate_one_run(df, params, rng) for _ in range(n_runs)]


def aggregate_from_snapshots(snapshots: dict[str, nx.Graph]) -> nx.Graph:
    """Merge all snapshot graphs into one aggregate bipartite graph."""
    G_agg = nx.Graph()
    G_agg.graph["window"] = "ALL"
    for G in snapshots.values():
        for u, v, data in G.edges(data=True):
            if G_agg.has_edge(u, v):
                G_agg[u][v]["weight"] += data["weight"]
            else:
                if not G_agg.has_node(u):
                    G_agg.add_node(u, **G.nodes[u])
                if not G_agg.has_node(v):
                    G_agg.add_node(v, **G.nodes[v])
                G_agg.add_edge(u, v, weight=data["weight"])
    return G_agg


# ══════════════════════════════════════════════════════════════════════════════
# 5.  STATISTICS EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def graph_stats_suite(G_agg: nx.Graph, snapshots: dict[str, nx.Graph]) -> dict:
    """
    Unified statistics over a (snapshots, aggregate) pair.
    Used identically on observed and synthetic graph collections.
    """
    s: dict = {}
    s.update(degree_stats(G_agg))
    s.update(concentration_stats(G_agg))
    s.update(bipartite_assortativity(G_agg))

    persist_df = temporal_persistence(snapshots)
    if not persist_df.empty:
        s["mean_jaccard_persistence"]   = persist_df["jaccard_edge_similarity"].mean()
        s["mean_outlet_persistence"]    = persist_df["outlet_topic_persistence"].mean()
        s["mean_topic_turnover"]        = persist_df["topic_turnover_rate"].mean()
    else:
        s["mean_jaccard_persistence"]  = np.nan
        s["mean_outlet_persistence"]   = np.nan
        s["mean_topic_turnover"]       = np.nan

    # topic share distribution (entropy of topic degree sequence)
    t_nodes = topic_nodes(G_agg)
    if t_nodes:
        t_deg = np.array([G_agg.degree(n) for n in t_nodes], dtype=float)
        p = t_deg / t_deg.sum()
        s["topic_entropy"] = float(-np.sum(p * np.log(p + 1e-12)))
    else:
        s["topic_entropy"] = np.nan

    return s


def jaccard_vs_observed(
    observed_snaps: dict[str, nx.Graph],
    synthetic_snaps: dict[str, nx.Graph],
) -> float:
    """Mean per-window Jaccard similarity between observed and synthetic edge sets."""
    windows = sorted(set(observed_snaps) & set(synthetic_snaps))
    if not windows:
        return 0.0
    vals = [jaccard_edgesets(observed_snaps[w], synthetic_snaps[w]) for w in windows]
    return float(np.mean(vals))


def outlet_deg_sequence(G: nx.Graph) -> np.ndarray:
    return np.array([G.degree(n) for n in outlet_nodes(G)], dtype=float)


def topic_deg_sequence(G: nx.Graph) -> np.ndarray:
    return np.array([G.degree(n) for n in topic_nodes(G)], dtype=float)


# ══════════════════════════════════════════════════════════════════════════════
# 6.  PARAMETER FITTING  (grid search)
# ══════════════════════════════════════════════════════════════════════════════

def _objective(
    df: pd.DataFrame,
    observed_G: nx.Graph,
    observed_snaps: dict[str, nx.Graph],
    params: ModelParams,
    n_runs: int = 20,
    seed: int = 0,
) -> float:
    """
    Composite loss = KS_outlet_deg + KS_topic_deg + |Δ_HHI| + (1 - mean_jaccard)
    Lower is better.
    """
    runs = run_simulations(df, params, n_runs=n_runs, seed=seed)
    obs_o = outlet_deg_sequence(observed_G)
    obs_t = topic_deg_sequence(observed_G)
    obs_hhi = concentration_stats(observed_G)["mean_outlet_hhi"]

    ks_o_list, ks_t_list, hhi_list, jac_list = [], [], [], []
    for snaps in runs:
        G_s = aggregate_from_snapshots(snaps)
        syn_o = outlet_deg_sequence(G_s)
        syn_t = topic_deg_sequence(G_s)
        if len(obs_o) > 0 and len(syn_o) > 0:
            ks_o_list.append(stats.ks_2samp(obs_o, syn_o).statistic)
        if len(obs_t) > 0 and len(syn_t) > 0:
            ks_t_list.append(stats.ks_2samp(obs_t, syn_t).statistic)
        syn_hhi = concentration_stats(G_s)["mean_outlet_hhi"]
        if not (np.isnan(obs_hhi) or np.isnan(syn_hhi)):
            hhi_list.append(abs(obs_hhi - syn_hhi))
        jac_list.append(jaccard_vs_observed(observed_snaps, snaps))

    loss = (
        (np.mean(ks_o_list) if ks_o_list else 1.0) +
        (np.mean(ks_t_list) if ks_t_list else 1.0) +
        (np.mean(hhi_list)  if hhi_list  else 1.0) +
        (1.0 - np.mean(jac_list) if jac_list else 1.0)
    )
    return loss


def grid_search(
    df: pd.DataFrame,
    observed_G: nx.Graph,
    observed_snaps: dict[str, nx.Graph],
    param_grid: dict | None = None,
    n_runs_per_cell: int = 20,
    verbose: bool = True,
) -> tuple[ModelParams, pd.DataFrame]:
    """
    Grid search over (alpha, beta, gamma, epsilon).
    Returns (best_params, full_results_DataFrame).
    """
    if param_grid is None:
        param_grid = {
            "alpha":   [0.0, 0.5, 1.0, 2.0],
            "beta":    [0.0, 0.5, 1.0, 2.0],
            "gamma":   [0.0, 0.5, 1.0],
            "epsilon": [0.01, 0.1, 1.0],
        }

    combos = list(product(
        param_grid["alpha"], param_grid["beta"],
        param_grid["gamma"], param_grid["epsilon"],
    ))
    print(f"Grid search: {len(combos)} combinations × {n_runs_per_cell} runs each")

    rows = []
    for i, (a, b, g, e) in enumerate(combos):
        p = ModelParams(alpha=a, beta=b, gamma=g, epsilon=e)
        loss = _objective(df, observed_G, observed_snaps, p,
                          n_runs=n_runs_per_cell, seed=i)
        rows.append({"alpha": a, "beta": b, "gamma": g, "epsilon": e, "loss": loss})
        if verbose and (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(combos)}  best so far: "
                  f"{min(r['loss'] for r in rows):.4f}")

    results_df = pd.DataFrame(rows).sort_values("loss").reset_index(drop=True)
    best = results_df.iloc[0]
    best_params = ModelParams(
        alpha=best["alpha"], beta=best["beta"],
        gamma=best["gamma"], epsilon=best["epsilon"],
    )
    print(f"\nBest params: {best_params.label()}  loss={best['loss']:.4f}")
    return best_params, results_df


# ══════════════════════════════════════════════════════════════════════════════
# 7.  MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def compare_models(
    df: pd.DataFrame,
    observed_G: nx.Graph,
    observed_snaps: dict[str, nx.Graph],
    fitted_params: ModelParams | None = None,
    n_runs: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Run all preset models + optionally a fitted model, collect statistics,
    and return a tidy DataFrame for plotting.

    Returns:
        summary_df  — one row per (model, statistic) with mean ± std
        raw_stats   — {model_name: [dict_per_run]}
    """
    models = dict(PRESET_PARAMS)
    if fitted_params is not None:
        models["Fitted model"] = fitted_params

    # observed statistics (scalar, not from runs)
    obs_stats = graph_stats_suite(observed_G, observed_snaps)

    KEY_STATS = [
        "outlet_deg_mean", "topic_deg_mean",
        "outlet_deg_gini", "topic_deg_gini",
        "mean_outlet_hhi", "mean_topic_hhi",
        "outlet_proj_deg_assortativity",
        "mean_jaccard_persistence",
        "topic_entropy",
    ]

    raw_stats: dict[str, list[dict]] = {"Observed": [obs_stats]}
    summary_rows = []

    for model_name, params in models.items():
        print(f"  Simulating: {model_name} …", end=" ", flush=True)
        rng = np.random.default_rng(seed)
        run_stats = []
        for _ in range(n_runs):
            snaps = simulate_one_run(df, params, rng)
            G_s   = aggregate_from_snapshots(snaps)
            s = graph_stats_suite(G_s, snaps)
            s["jaccard_vs_observed"] = jaccard_vs_observed(observed_snaps, snaps)
            run_stats.append(s)
        raw_stats[model_name] = run_stats
        print("done")

        all_keys = KEY_STATS + ["jaccard_vs_observed"]
        for stat in all_keys:
            vals = [r.get(stat, np.nan) for r in run_stats]
            vals = [v for v in vals if not np.isnan(v)]
            summary_rows.append({
                "model": model_name,
                "stat":  stat,
                "mean":  np.mean(vals) if vals else np.nan,
                "std":   np.std(vals)  if vals else np.nan,
                "observed": obs_stats.get(stat, np.nan),
            })

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, raw_stats


# ══════════════════════════════════════════════════════════════════════════════
# 8.  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

_MODEL_COLOURS = {
    "Observed":              "#2c2c2c",
    "ER (uniform)":          "#aec6cf",
    "Popularity only":       "#fdae61",
    "Commitment only":       "#74add1",
    "Pop + Commit":          "#f46d43",
    "Full (+ Coordination)": "#d73027",
    "Fitted model":          "#4dac26",
}


def plot_degree_envelopes(
    df: pd.DataFrame,
    observed_G: nx.Graph,
    fitted_params: ModelParams | None = None,
    n_runs: int = 200,
    seed: int = 42,
) -> None:
    """
    CDF of outlet degree and topic degree: observed curve against
    mean ± 95 % CI envelopes for each model.
    """
    models_to_plot = {
        "ER (uniform)":          PRESET_PARAMS["ER (uniform)"],
        "Popularity only":       PRESET_PARAMS["Popularity only"],
        "Full (+ Coordination)": PRESET_PARAMS["Full (+ Coordination)"],
    }
    if fitted_params is not None:
        models_to_plot["Fitted model"] = fitted_params

    # collect synthetic degree sequences
    synth_o: dict[str, list[np.ndarray]] = {m: [] for m in models_to_plot}
    synth_t: dict[str, list[np.ndarray]] = {m: [] for m in models_to_plot}

    rng = np.random.default_rng(seed)
    for model_name, params in models_to_plot.items():
        print(f"  Degree envelopes: {model_name} …", end=" ", flush=True)
        for _ in range(n_runs):
            snaps = simulate_one_run(df, params, rng)
            G_s   = aggregate_from_snapshots(snaps)
            synth_o[model_name].append(outlet_deg_sequence(G_s))
            synth_t[model_name].append(topic_deg_sequence(G_s))
        print("done")

    obs_o = outlet_deg_sequence(observed_G)
    obs_t = topic_deg_sequence(observed_G)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Degree CDF: Observed vs Model Envelopes", fontweight="bold")

    for ax, obs_seq, synth_dict, xlabel in zip(
        axes,
        [obs_o, obs_t],
        [synth_o, synth_t],
        ["Outlet degree", "Topic degree"],
    ):
        # observed CDF
        if len(obs_seq) > 0:
            x_obs = np.sort(obs_seq)
            y_obs = np.arange(1, len(x_obs) + 1) / len(x_obs)
            ax.step(x_obs, y_obs, color=_MODEL_COLOURS["Observed"],
                    linewidth=2.0, label="Observed", where="post", zorder=5)

        for model_name, seqs in synth_dict.items():
            col = _MODEL_COLOURS.get(model_name, "grey")
            # align all sequences to common support
            max_deg = max((s.max() for s in seqs if len(s) > 0), default=1)
            x_grid = np.arange(0, int(max_deg) + 2)
            cdfs = []
            for seq in seqs:
                if len(seq) == 0:
                    continue
                cdf_vals = np.array([(seq <= x).mean() for x in x_grid])
                cdfs.append(cdf_vals)
            if not cdfs:
                continue
            cdfs = np.array(cdfs)
            mean_cdf = cdfs.mean(axis=0)
            lo  = np.percentile(cdfs, 2.5, axis=0)
            hi  = np.percentile(cdfs, 97.5, axis=0)
            ax.step(x_grid, mean_cdf, color=col, linewidth=1.3,
                    label=model_name, where="post", alpha=0.9)
            ax.fill_between(x_grid, lo, hi, step="post",
                            color=col, alpha=0.12)

        ax.set_xlabel(xlabel)
        ax.set_ylabel("CDF")
        ax.legend(fontsize=8, loc="lower right")
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = FIGURES_DIR / "model_degree_envelopes.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  saved → {out}")


def plot_metric_comparison(summary_df: pd.DataFrame) -> None:
    """
    Side-by-side violin/bar comparison of key metrics across models.
    Observed value shown as a horizontal dashed line.
    """
    metrics = [
        ("outlet_deg_mean",              "Mean outlet degree"),
        ("outlet_deg_gini",              "Outlet degree Gini"),
        ("mean_outlet_hhi",              "Mean outlet HHI"),
        ("outlet_proj_deg_assortativity","Outlet proj. assortativity"),
        ("mean_jaccard_persistence",     "Mean temporal Jaccard"),
        ("jaccard_vs_observed",          "Mean Jaccard vs observed"),
        ("topic_entropy",                "Topic entropy (bits)"),
    ]
    metrics = [(c, l) for c, l in metrics if c in summary_df["stat"].values]

    n = len(metrics)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    fig.suptitle("Model Comparison: Key Statistics (mean ± 95 % CI)", fontweight="bold")
    axes_flat = axes.flatten() if n > 1 else [axes]

    for ax, (stat, title) in zip(axes_flat, metrics):
        sub = summary_df[summary_df["stat"] == stat].copy()
        obs_val = sub["observed"].iloc[0] if not sub.empty else np.nan

        model_names = sub["model"].tolist()
        means = sub["mean"].tolist()
        stds  = sub["std"].tolist()
        ci95  = [1.96 * s for s in stds]

        colours = [_MODEL_COLOURS.get(m, "grey") for m in model_names]
        x_pos = np.arange(len(model_names))
        bars = ax.bar(x_pos, means, yerr=ci95, color=colours,
                      capsize=4, edgecolor="white", alpha=0.85)

        if not np.isnan(obs_val):
            ax.axhline(obs_val, color=_MODEL_COLOURS["Observed"],
                       linestyle="--", linewidth=1.5, label=f"Observed={obs_val:.3f}")
            ax.legend(fontsize=7)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(model_names, rotation=30, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    plt.tight_layout()
    out = FIGURES_DIR / "model_metric_comparison.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  saved → {out}")


def plot_jaccard_per_window(
    df: pd.DataFrame,
    observed_snaps: dict[str, nx.Graph],
    fitted_params: ModelParams | None = None,
    n_runs: int = 100,
    seed: int = 42,
) -> None:
    """
    For each time window, plot mean Jaccard similarity between the observed
    snapshot and each model's synthetic snapshot.
    """
    models_to_plot = {
        "ER (uniform)":          PRESET_PARAMS["ER (uniform)"],
        "Pop + Commit":          PRESET_PARAMS["Pop + Commit"],
        "Full (+ Coordination)": PRESET_PARAMS["Full (+ Coordination)"],
    }
    if fitted_params is not None:
        models_to_plot["Fitted model"] = fitted_params

    windows = sorted(observed_snaps.keys())
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_title("Per-window Jaccard similarity: Observed vs Synthetic", fontweight="bold")

    rng = np.random.default_rng(seed)
    for model_name, params in models_to_plot.items():
        per_window: dict[str, list[float]] = defaultdict(list)
        for _ in range(n_runs):
            snaps = simulate_one_run(df, params, rng)
            for w in windows:
                if w in snaps:
                    per_window[w].append(jaccard_edgesets(observed_snaps[w], snaps[w]))

        means = [np.mean(per_window[w]) if per_window[w] else 0.0 for w in windows]
        col   = _MODEL_COLOURS.get(model_name, "grey")
        ax.plot(range(len(windows)), means, marker="o", markersize=3,
                linewidth=1.2, label=model_name, color=col)

    ax.set_xticks(range(len(windows)))
    ax.set_xticklabels(windows, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Jaccard similarity")
    ax.set_xlabel("Window")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIGURES_DIR / "jaccard_per_window.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  saved → {out}")


def plot_topic_share_comparison(
    df: pd.DataFrame,
    observed_G: nx.Graph,
    fitted_params: ModelParams | None = None,
    n_runs: int = 200,
    seed: int = 42,
) -> None:
    """
    Bar chart comparing the topic degree distribution (share of outlet-coverage
    per topic) between observed data and each model.
    """
    models_to_plot = {
        "ER (uniform)":          PRESET_PARAMS["ER (uniform)"],
        "Popularity only":       PRESET_PARAMS["Popularity only"],
        "Full (+ Coordination)": PRESET_PARAMS["Full (+ Coordination)"],
    }
    if fitted_params is not None:
        models_to_plot["Fitted model"] = fitted_params

    all_topics = sorted([n[1] for n in topic_nodes(observed_G)])
    obs_topic_deg = {
        n[1]: observed_G.degree(n)
        for n in topic_nodes(observed_G)
    }
    obs_total = sum(obs_topic_deg.values()) or 1
    obs_shares = np.array([obs_topic_deg.get(t, 0) / obs_total for t in all_topics])

    # synthetic mean shares per topic
    synth_shares: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    for model_name, params in models_to_plot.items():
        run_shares = []
        for _ in range(n_runs):
            snaps = simulate_one_run(df, params, rng)
            G_s = aggregate_from_snapshots(snaps)
            t_nodes_s = {n[1]: G_s.degree(n) for n in topic_nodes(G_s)}
            total = sum(t_nodes_s.values()) or 1
            run_shares.append([t_nodes_s.get(t, 0) / total for t in all_topics])
        synth_shares[model_name] = np.array(run_shares).mean(axis=0)

    x = np.arange(len(all_topics))
    n_models = len(models_to_plot)
    width = 0.8 / (n_models + 1)

    fig, ax = plt.subplots(figsize=(max(10, len(all_topics) * 1.3), 5))
    ax.bar(x - 0.4 + width / 2, obs_shares, width,
           color=_MODEL_COLOURS["Observed"], label="Observed", alpha=0.9)
    for i, (model_name, shares) in enumerate(synth_shares.items()):
        ax.bar(x - 0.4 + width * (i + 1.5), shares, width,
               color=_MODEL_COLOURS.get(model_name, "grey"),
               label=model_name, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(all_topics, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Share of outlet-topic edges")
    ax.set_title("Topic share: Observed vs Model", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIGURES_DIR / "topic_share_comparison.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  saved → {out}")


def plot_grid_search_heatmap(results_df: pd.DataFrame) -> None:
    """
    Heatmap of grid-search loss over (alpha, beta) for each gamma slice.
    Only drawn if results_df is provided.
    """
    if results_df is None or results_df.empty:
        return
    gammas = sorted(results_df["gamma"].unique())
    epsilons = sorted(results_df["epsilon"].unique())
    # pick the best epsilon for each (alpha, beta, gamma) combination
    best_eps = results_df.groupby(["alpha", "beta", "gamma"])["loss"].min().reset_index()

    n_gamma = len(gammas)
    fig, axes = plt.subplots(1, n_gamma, figsize=(5 * n_gamma, 4), sharey=True)
    if n_gamma == 1:
        axes = [axes]
    fig.suptitle("Grid Search Loss (α × β slices per γ, best ε)", fontweight="bold")

    for ax, g in zip(axes, gammas):
        sub = best_eps[best_eps["gamma"] == g]
        pivot = sub.pivot(index="beta", columns="alpha", values="loss")
        sns.heatmap(pivot, ax=ax, annot=True, fmt=".3f", cmap="YlOrRd_r",
                    cbar=True, linewidths=0.5)
        ax.set_title(f"γ = {g}", fontsize=10)
        ax.set_xlabel("α (popularity)")
        ax.set_ylabel("β (commitment)")

    plt.tight_layout()
    out = FIGURES_DIR / "grid_search_heatmap.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  saved → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# 9.  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 65)
    print("  NELA-PS: Stochastic Topic Selection Model")
    print("=" * 65)

    # ── load observed data (reuse analysis pipeline) ───────────────────────
    print("\n[0] Loading and preprocessing observed data")
    df = load_data(DATA_PATH)
    df = extract_topics(df)
    df = assign_windows(df, TIME_WINDOW)

    observed_snaps = build_temporal_graphs(df)
    observed_G     = build_aggregate_graph(df)
    print(f"    Observed aggregate: {observed_G.number_of_nodes()} nodes, "
          f"{observed_G.number_of_edges()} edges")

    # ── optional: grid search for best-fit parameters ─────────────────────
    # (set RUN_GRID_SEARCH = True to enable; can take several minutes)
    RUN_GRID_SEARCH = False
    fitted_params: ModelParams | None = None
    grid_results: pd.DataFrame | None = None

    if RUN_GRID_SEARCH:
        print("\n[1] Grid search for best-fit parameters")
        fitted_params, grid_results = grid_search(
            df, observed_G, observed_snaps,
            param_grid={
                "alpha":   [0.0, 0.5, 1.0, 2.0],
                "beta":    [0.0, 0.5, 1.0, 2.0],
                "gamma":   [0.0, 0.5, 1.0],
                "epsilon": [0.01, 0.1, 1.0],
            },
            n_runs_per_cell=20,
        )
        grid_results.to_csv(FIGURES_DIR / "grid_search_results.csv", index=False)
    else:
        print("\n[1] Using preset 'Full' model parameters (skip grid search)")
        fitted_params = PRESET_PARAMS["Full (+ Coordination)"]

    # ── model comparison ───────────────────────────────────────────────────
    print("\n[2] Comparing all models (200 runs each)")
    summary_df, raw_stats = compare_models(
        df, observed_G, observed_snaps,
        fitted_params=fitted_params,
        n_runs=200,
    )
    summary_df.to_csv(FIGURES_DIR / "model_comparison_summary.csv", index=False)

    print("\n    Summary (mean ± std):")
    for stat in ["outlet_deg_mean", "outlet_deg_gini", "mean_outlet_hhi",
                 "jaccard_vs_observed", "mean_jaccard_persistence"]:
        sub = summary_df[summary_df["stat"] == stat][["model", "mean", "std", "observed"]]
        print(f"\n  {stat}:")
        print(sub.to_string(index=False))

    # ── visualisations ─────────────────────────────────────────────────────
    print("\n[3] Generating figures →", FIGURES_DIR)
    plot_degree_envelopes(df, observed_G, fitted_params, n_runs=200)
    plot_metric_comparison(summary_df)
    plot_jaccard_per_window(df, observed_snaps, fitted_params, n_runs=100)
    plot_topic_share_comparison(df, observed_G, fitted_params, n_runs=200)
    if grid_results is not None:
        plot_grid_search_heatmap(grid_results)

    print("\nAll outputs saved.")
    print("=" * 65)


if __name__ == "__main__":
    main()
