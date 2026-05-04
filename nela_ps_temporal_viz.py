"""
nela_ps_temporal_viz.py
Temporal bipartite graph visualisation — NELA-PS sample dataset.

Outputs (both in figures/sample/):
  temporal_evolution.gif          animated GIF, one frame per monthly window
  temporal_evolution_panel.png    static 8-panel figure of selected windows
"""

import importlib
import sys
import warnings
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# ── reuse analysis script ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
_a = importlib.import_module("nela_ps_analysis_sample")

FIGURES_DIR = _a.FIGURES_DIR

# ══════════════════════════════════════════════════════════════════
# 1.  DATA PREPARATION
# ══════════════════════════════════════════════════════════════════

df = _a.load_data(_a.DATA_PATH)
df = _a.extract_topics(df)
df = _a.assign_windows(df, _a.TIME_WINDOW)
snapshots = _a.build_temporal_graphs(df)

windows = sorted(snapshots.keys())
N_WIN   = len(windows)

# ── fixed topic y-positions (same in every frame) ─────────────────────────────
# Order: keyword topics first (most to least frequent), LDA at bottom
TOPIC_ORDER = [
    "sports_rankings",
    "campaign_finance",
    "salary_compensation",
    "government_records",
    "real_estate",
    "business_finance",
    "health_public",
    "lda_topic_8",
    "lda_topic_1",
    "lda_topic_6",
    "lda_topic_7",
]
observed_topics = {
    n[1]
    for G in snapshots.values()
    for n, d in G.nodes(data=True)
    if d.get("bipartite") == 1
}
topic_list = [t for t in TOPIC_ORDER if t in observed_topics]
topic_list += sorted(observed_topics - set(topic_list))   # any stragglers

N_TOPICS = len(topic_list)
TOPIC_Y  = {t: 1.0 - i / max(N_TOPICS - 1, 1) for i, t in enumerate(topic_list)}

# ── outlet → network mapping ───────────────────────────────────────────────────
outlet_to_network = (
    df.drop_duplicates("source").set_index("source")["network"].to_dict()
)

# ── visual constants ───────────────────────────────────────────────────────────
NETWORK_COLOR = {
    "Metric Media":                               "#1565C0",   # blue
    "LGIS":                                       "#2E7D32",   # green
    "Metro Business Network (Franklin Archer)":   "#7B1FA2",   # purple
    "Franklin Archer":                            "#E65100",   # orange
}
TOPIC_NODE_COLOR = "#F57F17"    # amber
NEW_EDGE_COL     = "#42A5F5"    # sky blue
PERS_EDGE_COL    = "#EF5350"    # red
BG               = "#F5F5F5"


def _outlet_color(name: str) -> str:
    net = outlet_to_network.get(name, "")
    return NETWORK_COLOR.get(net, "#607D8B")   # grey fallback


def _short(name: str, n: int = 20) -> str:
    return name if len(name) <= n else name[:n - 1] + "…"


# ══════════════════════════════════════════════════════════════════
# 2.  CORE DRAWING FUNCTION
# ══════════════════════════════════════════════════════════════════

def draw_snapshot(ax: plt.Axes, G, prev_G=None,
                  title: str = "", show_legend: bool = True) -> None:
    """Draw one bipartite snapshot onto *ax*."""
    ax.set_facecolor(BG)
    ax.set_xlim(-0.10, 1.18)
    ax.set_ylim(-0.10, 1.10)
    ax.axis("off")

    outlets = _a.outlet_nodes(G)
    topics  = _a.topic_nodes(G)

    if not outlets:
        ax.set_title(title, fontsize=9, fontweight="bold")
        return

    # outlet y-positions: evenly spread in [0.05, 0.95], alphabetical order
    out_names = sorted(n[1] for n in outlets)
    n_out = len(out_names)
    lo, hi = 0.05, 0.95
    if n_out == 1:
        out_y = {out_names[0]: 0.5}
    else:
        out_y = {nm: lo + (hi - lo) * i / (n_out - 1)
                 for i, nm in enumerate(out_names)}

    pos = {}
    for n in outlets:
        pos[n] = (0.0, out_y[n[1]])
    for n in topics:
        pos[n] = (1.0, TOPIC_Y.get(n[1], 0.5))

    # persistent edges from the previous window
    prev_edges = set()
    if prev_G is not None:
        prev_edges = {frozenset(e[:2]) for e in prev_G.edges()}

    max_w = max((d["weight"] for _, _, d in G.edges(data=True)), default=1)

    # ── edges ──────────────────────────────────────────────────────
    for o, t, data in G.edges(data=True):
        w    = data["weight"]
        pers = frozenset([o, t]) in prev_edges
        col   = PERS_EDGE_COL if pers else NEW_EDGE_COL
        alpha = 0.30 + 0.60 * (w / max_w)
        lw    = 0.7  + 2.8  * (w / max_w)
        ax.plot([pos[o][0], pos[t][0]],
                [pos[o][1], pos[t][1]],
                color=col, alpha=alpha, lw=lw,
                solid_capstyle="round", zorder=1)

    # ── outlet nodes ───────────────────────────────────────────────
    for n in outlets:
        x, y = pos[n]
        ax.scatter(x, y,
                   s=55 + 25 * G.degree(n),
                   color=_outlet_color(n[1]),
                   edgecolors="white", linewidths=0.8,
                   zorder=4)
        ax.text(x - 0.030, y, _short(n[1]),
                ha="right", va="center",
                fontsize=5.2, color="#212121")

    # ── topic nodes ────────────────────────────────────────────────
    for n in topics:
        x, y = pos[n]
        ax.scatter(x, y,
                   s=80 + 20 * G.degree(n),
                   color=TOPIC_NODE_COLOR,
                   marker="s",
                   edgecolors="white", linewidths=0.8,
                   zorder=4)
        label = n[1].replace("_", " ")
        ax.text(x + 0.030, y, label,
                ha="left", va="center",
                fontsize=6.0, fontweight="bold",
                color="#BF360C")

    # ── column headers ─────────────────────────────────────────────
    ax.text(0.0,  1.075, "OUTLETS",
            ha="center", va="bottom",
            fontsize=6.5, fontweight="bold", color="#0D47A1")
    ax.text(1.0,  1.075, "TOPICS",
            ha="center", va="bottom",
            fontsize=6.5, fontweight="bold", color="#E65100")

    ax.set_title(title, fontsize=8.5, fontweight="bold", pad=6)

    # ── legend ─────────────────────────────────────────────────────
    if show_legend:
        legend_items = [
            Line2D([0], [0], color=NEW_EDGE_COL,  lw=2.0, label="New edge"),
            Line2D([0], [0], color=PERS_EDGE_COL, lw=2.0, label="Persistent edge"),
        ] + [
            mpatches.Patch(
                color=col,
                label=net.replace(" (Franklin Archer)", "").replace(
                    "Metro Business Network", "Metro Business"
                ),
            )
            for net, col in NETWORK_COLOR.items()
        ]
        ax.legend(
            handles=legend_items,
            loc="lower center",
            bbox_to_anchor=(0.50, -0.09),
            ncol=3,
            fontsize=5.0,
            framealpha=0.85,
            handlelength=1.1,
            handletextpad=0.4,
            columnspacing=0.7,
        )


# ══════════════════════════════════════════════════════════════════
# 3.  ANIMATED GIF
# ══════════════════════════════════════════════════════════════════

print("Building animated GIF …")

fig = plt.figure(figsize=(13, 7.8), facecolor=BG)
gs  = fig.add_gridspec(2, 1, height_ratios=[15, 1], hspace=0.06)
ax_main = fig.add_subplot(gs[0])
ax_time = fig.add_subplot(gs[1])


def _draw_timeline(frame_idx: int) -> None:
    ax_time.clear()
    ax_time.set_facecolor("#E0E0E0")
    ax_time.set_xlim(0, N_WIN)
    ax_time.set_ylim(0, 1)
    ax_time.axis("off")

    for i, w in enumerate(windows):
        col  = "#1565C0" if i == frame_idx else "#BDBDBD"
        # bar height ∝ edge count for a "sparkline" feel
        h = 0.3 + 0.7 * snapshots[w].number_of_edges() / 15
        ax_time.bar(i + 0.5, h, width=0.75, color=col, align="center",
                    bottom=(1 - h) / 2)

    # year labels
    prev_year = None
    for i, w in enumerate(windows):
        yr = w[:4]
        if yr != prev_year:
            ax_time.text(i + 0.5, 0.04, yr,
                         ha="center", va="bottom",
                         fontsize=5.5, color="#424242")
            prev_year = yr

    ax_time.text(N_WIN / 2, -0.5,
                 "Monthly windows  (bar height ∝ edge count)",
                 ha="center", va="top",
                 fontsize=5.5, color="#757575",
                 transform=ax_time.transData)


def update(frame_idx: int) -> None:
    ax_main.clear()
    w    = windows[frame_idx]
    G    = snapshots[w]
    prev = snapshots[windows[frame_idx - 1]] if frame_idx > 0 else None

    n_o = len(_a.outlet_nodes(G))
    n_t = len(_a.topic_nodes(G))
    n_e = G.number_of_edges()
    title = f"{w}   ·   {n_o} outlets   ·   {n_t} topics   ·   {n_e} edges"

    draw_snapshot(ax_main, G, prev, title=title, show_legend=True)
    _draw_timeline(frame_idx)


anim = animation.FuncAnimation(
    fig, update, frames=N_WIN, interval=1500, repeat=True
)

out_gif = FIGURES_DIR / "temporal_evolution.gif"
anim.save(str(out_gif), writer="pillow", fps=1, dpi=100)
print(f"  saved → {out_gif}")
plt.close()


# ══════════════════════════════════════════════════════════════════
# 4.  STATIC 8-PANEL FIGURE
# ══════════════════════════════════════════════════════════════════

print("Building static panel figure …")

PANEL_WINDOWS = [
    "2021-05",   # first window
    "2021-10",   # peak activity
    "2022-02",   # largest window (15 outlets)
    "2022-04",   # single-topic window (all sports)
    "2022-09",   # stable mid-period
    "2022-12",   # collapse begins
    "2023-02",   # sparse, 5 outlets / 5 topics
    "2024-01",   # final window (1 outlet / 1 topic)
]
panel_wins = [w for w in PANEL_WINDOWS if w in snapshots]

NCOLS = 4
NROWS = int(np.ceil(len(panel_wins) / NCOLS))

fig2, axes = plt.subplots(
    NROWS, NCOLS,
    figsize=(NCOLS * 4.6, NROWS * 5.0),
    facecolor=BG,
)
fig2.suptitle(
    "Temporal Evolution of the Outlet–Topic Bipartite Graph  (selected windows)",
    fontsize=12, fontweight="bold", y=1.01,
)

axes_flat = axes.flatten() if NROWS > 1 else list(axes)

for idx, (ax, w) in enumerate(zip(axes_flat, panel_wins)):
    G    = snapshots[w]
    wi   = windows.index(w)
    prev = snapshots[windows[wi - 1]] if wi > 0 else None

    n_o = len(_a.outlet_nodes(G))
    n_e = G.number_of_edges()
    draw_snapshot(ax, G, prev,
                  title=f"{w}  ({n_o} outlets, {n_e} edges)",
                  show_legend=(idx == len(panel_wins) - 1))

for ax in axes_flat[len(panel_wins):]:
    ax.set_visible(False)

# shared figure-level legend
legend_items = [
    Line2D([0], [0], color=NEW_EDGE_COL,  lw=2.0, label="New edge"),
    Line2D([0], [0], color=PERS_EDGE_COL, lw=2.0, label="Persistent edge"),
] + [
    mpatches.Patch(
        color=col,
        label=net.replace(" (Franklin Archer)", "").replace(
            "Metro Business Network", "Metro Business"
        ),
    )
    for net, col in NETWORK_COLOR.items()
]
fig2.legend(
    handles=legend_items,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.025),
    ncol=6,
    fontsize=7.5,
    framealpha=0.9,
    handlelength=1.3,
    handletextpad=0.5,
    columnspacing=1.0,
)

plt.tight_layout()
out_panel = FIGURES_DIR / "temporal_evolution_panel.png"
fig2.savefig(str(out_panel), dpi=130, bbox_inches="tight")
print(f"  saved → {out_panel}")
plt.close()

print("\nDone.")
