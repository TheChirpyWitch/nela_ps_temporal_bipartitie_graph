"""
nela_ps_static_bipartite.py
Static (non-temporal) bipartite graph visualisations of the aggregate
NELA-PS outlet–topic network for structural comparison analysis.

Outputs (figures/sample/):
  static_bipartite_aggregate.png   full G_agg, outlets sorted by topic bundle
  static_bipartite_networks.png    per-network comparison (Metric Media,
                                   Metro Business, LGIS, Franklin Archer)
"""

import importlib
import sys
import warnings
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# ── reuse analysis script ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
_a = importlib.import_module("nela_ps_analysis_sample")
FIGURES_DIR = _a.FIGURES_DIR

# ══════════════════════════════════════════════════════════════════
# 1.  DATA
# ══════════════════════════════════════════════════════════════════

df = _a.load_data(_a.DATA_PATH)
df = _a.extract_topics(df)
df = _a.assign_windows(df, _a.TIME_WINDOW)
G_agg = _a.build_aggregate_graph(df)

outlets_all = _a.outlet_nodes(G_agg)
topics_all  = _a.topic_nodes(G_agg)

outlet_net  = df.drop_duplicates("source").set_index("source")["network"].to_dict()

# ── visual constants ───────────────────────────────────────────────────────────
NETWORK_COLOR = {
    "Metric Media":                               "#1565C0",
    "LGIS":                                       "#2E7D32",
    "Metro Business Network (Franklin Archer)":   "#7B1FA2",
    "Franklin Archer":                            "#E65100",
}
DEFAULT_COLOR = "#607D8B"

# topic palette (one colour per topic, used for edges)
TOPIC_ORDER = [
    "sports_rankings", "campaign_finance", "salary_compensation",
    "government_records", "real_estate", "business_finance",
    "health_public", "lda_topic_8", "lda_topic_1",
    "lda_topic_6", "lda_topic_7",
]
observed_topics = sorted({n[1] for n in topics_all})
TOPIC_LIST = [t for t in TOPIC_ORDER if t in observed_topics]
TOPIC_LIST += [t for t in observed_topics if t not in TOPIC_LIST]

_cmap = plt.cm.get_cmap("tab20", len(TOPIC_LIST))
TOPIC_COLOR = {t: _cmap(i) for i, t in enumerate(TOPIC_LIST)}

BG = "#F7F7F7"


def _outlet_color(name):
    return NETWORK_COLOR.get(outlet_net.get(name, ""), DEFAULT_COLOR)


def _short(name, n=22):
    return name if len(name) <= n else name[:n - 1] + "…"


def _primary_topic(G, outlet_node):
    """Topic with highest edge weight for this outlet node."""
    nbrs = list(G.neighbors(outlet_node))
    if not nbrs:
        return None
    return max(nbrs, key=lambda t: G[outlet_node][t]["weight"])


# ══════════════════════════════════════════════════════════════════
# 2.  LAYOUT HELPERS
# ══════════════════════════════════════════════════════════════════

def make_outlet_y(G, outlets, topic_order=TOPIC_LIST):
    """
    Sort outlets by: (primary-topic rank, network, name).
    Returns dict outlet_name -> y in [0, 1].
    """
    def _key(n):
        pt = _primary_topic(G, n)
        t_rank = topic_order.index(pt[1]) if (pt and pt[1] in topic_order) else 99
        net = outlet_net.get(n[1], "zzz")
        return (t_rank, net, n[1])

    sorted_outlets = sorted(outlets, key=_key)
    N = len(sorted_outlets)
    if N == 1:
        return {sorted_outlets[0][1]: 0.5}
    return {n[1]: i / (N - 1) for i, n in enumerate(sorted_outlets)}


def make_topic_y(G, outlets, outlet_y_map):
    """
    Place each topic node at the vertical centroid of its outlet neighbours.
    Returns dict topic_name -> y.
    """
    topic_y = {}
    for t in _a.topic_nodes(G):
        nbrs = [o for o in G.neighbors(t) if o in outlets or True]
        ys   = [outlet_y_map.get(o[1], 0.5) for o in nbrs]
        topic_y[t[1]] = float(np.mean(ys)) if ys else 0.5
    return topic_y


# ══════════════════════════════════════════════════════════════════
# 3.  CORE DRAWING FUNCTION
# ══════════════════════════════════════════════════════════════════

def draw_bipartite(ax, G, outlets, topics,
                   outlet_y_map, topic_y_map,
                   title="",
                   label_all_outlets=False,
                   label_multideg=True,
                   outlet_x=0.0, topic_x=1.0,
                   node_scale=1.0):
    ax.set_facecolor(BG)
    ax.set_xlim(outlet_x - 0.22, topic_x + 0.28)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")

    if not outlets:
        ax.set_title(title, fontsize=9, fontweight="bold")
        return

    max_w = max((d["weight"] for _, _, d in G.edges(data=True)), default=1)

    # ── edges ──────────────────────────────────────────────────────
    for o in outlets:
        o_x = outlet_x
        o_y = outlet_y_map.get(o[1], 0.5)
        for t in G.neighbors(o):
            if t not in topics:
                continue
            t_y  = topic_y_map.get(t[1], 0.5)
            w    = G[o][t]["weight"]
            col  = TOPIC_COLOR.get(t[1], "grey")
            alpha = 0.12 + 0.50 * (w / max_w)
            lw    = 0.4  + 1.4  * (w / max_w)
            ax.plot([o_x, topic_x], [o_y, t_y],
                    color=col, alpha=alpha, lw=lw,
                    solid_capstyle="round", zorder=1)

    # ── outlet nodes ───────────────────────────────────────────────
    for o in outlets:
        x = outlet_x
        y = outlet_y_map.get(o[1], 0.5)
        deg = G.degree(o)
        sz  = (30 + 20 * deg) * node_scale
        ax.scatter(x, y, s=sz, color=_outlet_color(o[1]),
                   edgecolors="white", linewidths=0.6, zorder=3)

        # label: always if label_all_outlets, else only multi-degree
        do_label = label_all_outlets or (label_multideg and deg > 1)
        if do_label:
            ax.text(x - 0.025, y, _short(o[1], 18),
                    ha="right", va="center",
                    fontsize=5.0, color="#1A237E", fontweight="bold")

    # ── topic nodes ────────────────────────────────────────────────
    for t in topics:
        x  = topic_x
        y  = topic_y_map.get(t[1], 0.5)
        deg = G.degree(t)
        sz  = (80 + 15 * deg) * node_scale
        col = TOPIC_COLOR.get(t[1], "grey")
        ax.scatter(x, y, s=sz, color=col,
                   marker="s", edgecolors="white", linewidths=0.8, zorder=3)
        label = t[1].replace("_", " ")
        ax.text(x + 0.025, y, label,
                ha="left", va="center",
                fontsize=6.5, fontweight="bold",
                color="#212121")

    # ── column headers ─────────────────────────────────────────────
    ax.text(outlet_x,  1.04, "OUTLETS",
            ha="center", fontsize=7, fontweight="bold", color="#0D47A1")
    ax.text(topic_x,   1.04, "TOPICS",
            ha="center", fontsize=7, fontweight="bold", color="#E65100")

    if title:
        ax.set_title(title, fontsize=9, fontweight="bold", pad=6)


# ══════════════════════════════════════════════════════════════════
# 4.  FIGURE 1 — FULL AGGREGATE BIPARTITE GRAPH
# ══════════════════════════════════════════════════════════════════

print("Building full aggregate static bipartite graph …")

outlet_y_agg = make_outlet_y(G_agg, outlets_all)
topic_y_agg  = make_topic_y(G_agg, outlets_all, outlet_y_agg)

fig1, ax1 = plt.subplots(figsize=(14, 10), facecolor=BG)

draw_bipartite(
    ax1, G_agg,
    outlets=outlets_all,
    topics=topics_all,
    outlet_y_map=outlet_y_agg,
    topic_y_map=topic_y_agg,
    title=("Aggregate Outlet–Topic Bipartite Graph  "
           "(all windows collapsed)\n"
           "Outlets sorted by primary topic · "
           "node size ∝ degree · "
           "edge colour = topic · "
           "labelled outlets have degree > 1"),
    label_all_outlets=False,
    label_multideg=True,
)

# ── network colour legend ──────────────────────────────────────────
net_handles = [
    mpatches.Patch(color=col, label=net.replace(
        " (Franklin Archer)", "").replace("Metro Business Network", "Metro Business"))
    for net, col in NETWORK_COLOR.items()
]
# topic colour legend (only the 8 keyword topics + lda_8 which is interpretable)
topic_handles = [
    mpatches.Patch(color=TOPIC_COLOR[t],
                   label=t.replace("_", " ").replace("lda topic 8", "education policy (LDA)"))
    for t in TOPIC_LIST
]

ax1.legend(
    handles=net_handles + topic_handles,
    loc="lower center",
    bbox_to_anchor=(0.45, -0.04),
    ncol=5,
    fontsize=6.5,
    framealpha=0.9,
    handlelength=1.2,
    handletextpad=0.4,
    columnspacing=0.8,
    title="Outlet network colour  ·  Edge/topic colour",
    title_fontsize=6.5,
)

# ── topic bundle annotations ───────────────────────────────────────
# Draw a bracket on the left side for each topic's outlet band
prev_y = None
for t_name in TOPIC_LIST:
    t_node = ("topic", t_name)
    if t_node not in G_agg:
        continue
    connected = [o for o in G_agg.neighbors(t_node)]
    if not connected:
        continue
    ys = sorted([outlet_y_agg.get(o[1], 0.5) for o in connected])
    y_lo, y_hi = ys[0], ys[-1]
    n_out = len(connected)
    mid_y = (y_lo + y_hi) / 2
    # small vertical bar on far left
    ax1.plot([-0.17, -0.17], [y_lo, y_hi],
             color=TOPIC_COLOR[t_name], lw=3.5, alpha=0.8,
             solid_capstyle="butt", zorder=2)
    ax1.text(-0.19, mid_y, f"{n_out}",
             ha="right", va="center",
             fontsize=6, color=TOPIC_COLOR[t_name], fontweight="bold")

ax1.text(-0.22, 1.00, "n=", ha="left", va="top",
         fontsize=5.5, color="#757575")
ax1.text(-0.22, 0.96, "outlets", ha="left", va="top",
         fontsize=5.0, color="#757575")

plt.tight_layout()
out1 = FIGURES_DIR / "static_bipartite_aggregate.png"
fig1.savefig(str(out1), dpi=140, bbox_inches="tight")
print(f"  saved → {out1}")
plt.close()


# ══════════════════════════════════════════════════════════════════
# 5.  FIGURE 2 — PER-NETWORK COMPARISON
# ══════════════════════════════════════════════════════════════════

print("Building per-network comparison figure …")

NETWORKS = [
    ("Metric Media",                               159),
    ("Metro Business Network (Franklin Archer)",     9),
    ("LGIS",                                         8),
    ("Franklin Archer",                              1),
]

# Fixed topic y-positions — same in every panel for easy cross-panel comparison
# Use the aggregate centroid positions so topics sit where their overall cluster is
FIXED_TOPIC_Y = topic_y_agg.copy()

fig2, axes = plt.subplots(1, 4, figsize=(18, 8), facecolor=BG)
fig2.suptitle(
    "Per-Network Bipartite Subgraphs  (same topic positions, consistent across panels)",
    fontsize=12, fontweight="bold", y=1.02,
)

for ax, (net_name, n_expected) in zip(axes, NETWORKS):
    # filter to this network's outlets
    net_outlets = [o for o in outlets_all
                   if outlet_net.get(o[1], "") == net_name]
    # build a subgraph view (nodes present, edges within bipartite set)
    net_topic_set = set()
    for o in net_outlets:
        for t in G_agg.neighbors(o):
            net_topic_set.add(t)
    net_topics = list(net_topic_set)

    # outlet y for this panel: sorted within this network
    net_out_y = make_outlet_y(G_agg, net_outlets)

    short_net = (net_name
                 .replace(" (Franklin Archer)", "")
                 .replace("Metro Business Network", "Metro Business"))
    n_edges = sum(1 for o in net_outlets for _ in G_agg.neighbors(o))
    title = (f"{short_net}\n"
             f"{len(net_outlets)} outlets · "
             f"{len(net_topics)} topics · "
             f"{n_edges} edges")

    draw_bipartite(
        ax, G_agg,
        outlets=net_outlets,
        topics=net_topics,
        outlet_y_map=net_out_y,
        topic_y_map=FIXED_TOPIC_Y,
        title=title,
        label_all_outlets=(len(net_outlets) <= 15),
        label_multideg=False,
        node_scale=1.5 if len(net_outlets) <= 10 else 1.0,
    )

    # shade the network colour band along the outlet column
    col = NETWORK_COLOR.get(net_name, DEFAULT_COLOR)
    ax.axvspan(-0.15, 0.08, alpha=0.06, color=col, zorder=0)

# shared legend
topic_handles = [
    mpatches.Patch(color=TOPIC_COLOR[t],
                   label=t.replace("_", " "))
    for t in TOPIC_LIST
    if ("topic", t) in G_agg
]
fig2.legend(
    handles=topic_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.04),
    ncol=6,
    fontsize=7.5,
    framealpha=0.9,
    handlelength=1.2,
    handletextpad=0.4,
    columnspacing=0.8,
    title="Edge / topic colour",
    title_fontsize=7.5,
)

plt.tight_layout()
out2 = FIGURES_DIR / "static_bipartite_networks.png"
fig2.savefig(str(out2), dpi=130, bbox_inches="tight")
print(f"  saved → {out2}")
plt.close()

print("\nDone.")
