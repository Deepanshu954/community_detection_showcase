"""
visualize.py — All matplotlib / plotly figure-generation functions.

Every function returns (fig, ax) or fig. Never calls plt.show().
"""

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
from collections import Counter


# ── Colour palette ──────────────────────────────────────────────────────
PRIMARY = "#1A3C5E"
SECONDARY = "#2471A3"
ACCENT = "#E67E22"
SUCCESS = "#27AE60"
GRID_STYLE = dict(alpha=0.25, linestyle="--")


def _style_ax(ax, title="", xlabel="", ylabel=""):
    """Apply consistent styling to an axes."""
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, **GRID_STYLE)


def plot_degree_dist(G):
    """Plot log-log degree distribution histogram.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    degrees = [d for _, d in G.degree()]
    fig, ax = plt.subplots(figsize=(8, 4))

    counts, bin_edges, _ = ax.hist(
        degrees, bins=50, color=PRIMARY, edgecolor="white", log=True
    )
    ax.set_xscale("log")
    _style_ax(
        ax,
        title="Degree Distribution (Log-Log Scale)",
        xlabel="Degree (log)",
        ylabel="Count (log)",
    )
    fig.tight_layout(pad=0.8)
    return fig


def plot_community_sizes(partition):
    """Plot community size distribution as a bar chart.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    comm_sizes = Counter(partition.values())
    sorted_comms = sorted(comm_sizes.items(), key=lambda x: x[1], reverse=True)
    ids = [str(c) for c, _ in sorted_comms]
    sizes = [s for _, s in sorted_comms]

    cmap = plt.colormaps.get_cmap("tab20").resampled(max(len(ids), 1))
    colors = [mcolors.to_hex(cmap(i)) for i in range(len(ids))]

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(ids, sizes, color=colors, edgecolor="white")
    ax.axhline(np.mean(sizes), color="red", linestyle="--", linewidth=1.2,
               label=f"Mean = {np.mean(sizes):.0f}")
    ax.legend()
    _style_ax(
        ax,
        title="Community Size Distribution",
        xlabel="Community ID",
        ylabel="Number of Nodes",
    )
    fig.tight_layout(pad=0.8)
    return fig


def plot_diffusion_spread(runs):
    """Plot cumulative diffusion spread over time steps (mean ± std ribbon).

    Parameters
    ----------
    runs : list of (activated_set, activation_time_dict)

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    # Compute cumulative activations per step for each run
    max_step = 0
    for _, at in runs:
        if at:
            max_step = max(max_step, max(at.values()))

    if max_step == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No diffusion data", transform=ax.transAxes,
                ha="center", va="center")
        return fig

    step_range = range(0, max_step + 1)
    curves = []
    for _, at in runs:
        curve = []
        for s in step_range:
            count = sum(1 for t in at.values() if t <= s)
            curve.append(count)
        curves.append(curve)

    curves = np.array(curves)
    mean_curve = curves.mean(axis=0)
    std_curve = curves.std(axis=0)

    fig, ax = plt.subplots(figsize=(8, 4))
    steps = list(step_range)
    ax.plot(steps, mean_curve, color=PRIMARY, linewidth=2, label="Mean spread")
    ax.fill_between(steps, mean_curve - std_curve, mean_curve + std_curve,
                     alpha=0.2, color=SECONDARY, label="±1 Std Dev")
    _style_ax(
        ax,
        title="Information Diffusion Spread Over Time",
        xlabel="Time Step",
        ylabel="Cumulative Activated Nodes",
    )
    ax.legend()
    fig.tight_layout(pad=0.8)
    return fig


def plot_intra_inter_pie(intra, inter):
    """Plot intra vs inter community activation pie chart.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["Intra-Community", "Inter-Community"]
    sizes = [intra, inter]
    colors = [PRIMARY, ACCENT]
    explode = (0.05, 0.05)

    ax.pie(
        sizes,
        labels=labels,
        explode=explode,
        colors=colors,
        autopct="%1.1f%%",
        textprops={"color": "white", "fontweight": "bold"},
        startangle=90,
    )
    ax.set_title("Intra vs Inter-Community Activations",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(pad=0.8)
    return fig
