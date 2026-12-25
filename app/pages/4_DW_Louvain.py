"""
Page 4 — DW-Louvain
Diffusion-Weighted Louvain: pipeline explanation and comparison with four other algorithms.
"""

import sys
import json
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="DW-Louvain", page_icon="⚡", layout="wide")

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

PRECOMP = PROJECT_ROOT / "data" / "precomputed"


@st.cache_data
def load_data():
    algo_comp = {}
    algo_diff = {}
    if (PRECOMP / "algo_comparison.json").exists():
        with open(PRECOMP / "algo_comparison.json") as f:
            algo_comp = json.load(f)
    if (PRECOMP / "algo_diffusion.json").exists():
        with open(PRECOMP / "algo_diffusion.json") as f:
            algo_diff = json.load(f)
    return algo_comp, algo_diff


algo_comp, algo_diff = load_data()

st.markdown("# ⚡ DW-Louvain — Diffusion-Weighted Detection")
st.markdown(
    "A two-stage pipeline that uses IC diffusion patterns to weight edges "
    "before running Louvain."
)
st.markdown("---")

# ── Pipeline Explanation ────────────────────────────────────────────────
st.markdown("### 🔬 The DW-Louvain Pipeline")

col1, col2 = st.columns(2)
with col1:
    st.markdown("""
    **Stage 1 — Compute Diffusion Weights**

    For each edge *(u, v)*, the diffusion weight is:

    > **w(u, v) = |{k : u ∈ Aₖ and v ∈ Aₖ}| / N**

    Where *Aₖ* is the activated set in simulation *k*,
    and *N* is the total simulations.

    The idea: edges within tight communities get higher weights,
    because both ends are often reached in the same simulation.
    """)

with col2:
    st.markdown("""
    **Stage 2 — Weighted Louvain**

    > **Q_w = (1/2W) Σᵢⱼ [w(i,j) − s(i)s(j)/2W] δ(cᵢ, cⱼ)**

    The weighted modularity uses diffusion weights
    instead of binary adjacency, making the algorithm
    aware of **information flow patterns**.

    The hope is that these communities hold information
    inside their borders better. The results below test this.
    """)

with st.expander("📝 Pseudocode"):
    st.code("""
function DW_Louvain(G, N, p):
    # Stage 1: Compute diffusion weights
    weights = {edge: 0 for edge in G.edges}
    for k = 1 to N:
        seed = random_node(G)
        A_k = IC_simulate(G, seed, p)
        for (u, v) in G.edges:
            if u in A_k and v in A_k:
                weights[(u,v)] += 1
    weights = weights / N  # normalize

    # Stage 2: Weighted Louvain
    G_w = copy(G)
    for (u,v) in G_w.edges:
        G_w[u][v].weight = weights[(u,v)]
    partition = Louvain(G_w, weight='weight')
    return partition
    """, language="python")

st.markdown("---")

# ── Results ─────────────────────────────────────────────────────────────
st.markdown("### 📊 Results")

if "DW-Louvain" not in algo_comp:
    st.error("Run `python3 precompute.py` first.")
    st.stop()

names = list(algo_comp)
fig = go.Figure()
for label, values, color in (
    ("Modularity Q", [algo_comp[n]["Q"] for n in names], "#1A3C5E"),
    ("Edges inside communities", [algo_comp[n]["edges_inside"] for n in names], "#9DB4C0"),
    ("Diffusion containment", [algo_diff[n]["containment"] for n in names], "#2471A3"),
):
    fig.add_trace(go.Bar(
        name=label, x=names, y=values, marker_color=color,
        text=[f"{v:.3f}" for v in values], textposition="outside",
    ))
fig.update_layout(
    barmode="group", yaxis_range=[0, 1.15], template="plotly_white", height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    pd.DataFrame({
        "Algorithm": names,
        "Modularity Q": [algo_comp[n]["Q"] for n in names],
        "Communities": [algo_comp[n]["n_communities"] for n in names],
        "Edges inside": [algo_comp[n]["edges_inside"] for n in names],
        "Containment": [algo_diff[n]["containment"] for n in names],
    }),
    use_container_width=True, hide_index=True,
)

louvain, dw = algo_comp["Louvain"], algo_comp["DW-Louvain"]
verdict = "higher than" if dw["Q"] > louvain["Q"] else "not higher than"

st.markdown("### 💡 What this shows")
st.markdown(f"""
- **DW-Louvain does not clearly beat Louvain here.** Its modularity is {dw["Q"]:.4f}, which is {verdict}
  plain Louvain's {louvain["Q"]:.4f}. Modularity is measured on the plain graph for every algorithm.
- **Containment says little by itself.** It is almost the same as the share of all edges that lie inside
  communities, so it mostly repeats what the communities look like and not how information spreads.
- **A likely reason:** with an activation chance of 10%, one simulation reaches about 70% of this dense network.
  Most edges then get similar weights, and little is left to tell them apart.
""")
