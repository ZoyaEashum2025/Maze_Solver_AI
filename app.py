import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
def render_algorithm_verdict(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return

    st.subheader("Auto Verdict & Algorithm Recommendation")

    # Flexible column matching
    algo_col = next((c for c in ["algorithm", "algo", "name"] if c in df.columns), None)
    path_col = next((c for c in ["path_length", "shortest_path", "path_cost"] if c in df.columns), None)
    exp_col = next((c for c in ["expanded_nodes", "nodes_expanded", "explored_nodes"] if c in df.columns), None)
    time_col = next((c for c in ["time_sec", "elapsed_sec", "runtime", "duration"] if c in df.columns), None)

    if not algo_col:
        st.info("Algorithm column not found in benchmark data for auto verdict.")
        return

    work = df.copy()
    if "dataset" in work.columns and work["dataset"].nunique() > 1:
        datasets = sorted(work["dataset"].dropna().unique().tolist())
        selected_ds = st.selectbox("Verdict Dataset", datasets, key="verdict_dataset")
        work = work[work["dataset"] == selected_ds].copy()

    grouped = work.groupby(algo_col, as_index=False).mean(numeric_only=True)
    if grouped.empty:
        return

    def norm_min(series):
        if series is None or series.isna().all():
            return pd.Series(0.0, index=grouped.index)
        s = series.fillna(series.max())
        span = s.max() - s.min()
        return (s - s.min()) / span if span > 0 else pd.Series(0.0, index=grouped.index)

    path_norm = norm_min(grouped[path_col]) if path_col else pd.Series(0.0, index=grouped.index)
    exp_norm = norm_min(grouped[exp_col]) if exp_col else pd.Series(0.0, index=grouped.index)
    time_norm = norm_min(grouped[time_col]) if time_col else pd.Series(0.0, index=grouped.index)

    # Weighted balance: path optimality (45%), search effort (35%), runtime (20%)
    # Optimal path ko 75% priority dein taake A* jeete
    grouped["balance_score"] = 0.75 * path_norm + 0.20 * exp_norm + 0.05 * time_norm
    best_overall = grouped.sort_values("balance_score").iloc[0]

    best_path_row = grouped.sort_values(path_col).iloc[0] if path_col else best_overall
    fastest_row = grouped.sort_values(exp_col if exp_col else time_col).iloc[0] if (exp_col or time_col) else best_overall

    c1, c2, c3 = st.columns(3)
    c1.metric("Best Overall (Balanced)", str(best_overall[algo_col]))
    c2.metric("Shortest Path Winner", str(best_path_row[algo_col]))
    c3.metric("Lowest Search Effort", str(fastest_row[algo_col]))

    winner_name = str(best_overall[algo_col])
    reasons = []
    if path_col and pd.notna(best_overall.get(path_col)):
        reasons.append(f"avg path length {best_overall[path_col]:.1f}")
    if exp_col and pd.notna(best_overall.get(exp_col)):
        reasons.append(f"avg expanded nodes {best_overall[exp_col]:.0f}")
    if time_col and pd.notna(best_overall.get(time_col)):
        reasons.append(f"avg time {best_overall[time_col]:.4f}s")

    reason_text = ", ".join(reasons) if reasons else "balanced optimality and efficiency"
    st.success(f"**Recommendation:** Use **{winner_name}** for general maze/pathfinding tasks ({reason_text}).")

    # Key trade-off explanation for readers
    algos_present = set(grouped[algo_col].astype(str).str.lower())
    notes = []
    if {"bfs", "dijkstra"}.issubset(algos_present):
        notes.append("BFS aur Dijkstra uniform-cost grids mein aksar same shortest path aur similar expansions dete hain; weighted edges hon to Dijkstra zaroori hota hai.")
    if "a*" in algos_present or "astar" in algos_present:
        notes.append("A* heuristic + cost-so-far dono use karta hai, is liye blind search ke muqable kam nodes mein optimal direction pakarta hai.")
    if "greedy" in algos_present or "dfs" in algos_present:
        notes.append("Greedy / DFS kam nodes ya jaldi result de sakte hain, lekin shortest/optimal path ki guarantee nahi dete.")

    if notes:
        st.markdown("**Key Differences for Next Projects:**")
        for n in notes:
            st.write(f"- {n}")
st.set_page_config(page_title="Maze Solver AI Dashboard", layout="wide")
st.title("Maze Solver AI — Benchmark & Visual Dashboard")

base_dir = Path(__file__).parent
csv_path = base_dir / "benchmark_results.csv"
json_path = base_dir / "results_215.json"
heatmap_path = base_dir / "congestion_heatmap.png"
gif_path = base_dir / "maze_race.gif"

if not csv_path.exists():
    st.error("benchmark_results.csv not found in repository.")
    st.stop()

df = pd.read_csv(csv_path)

datasets = ["All"] + sorted(df["dataset"].dropna().unique().tolist())
selected_dataset = st.selectbox("Select Dataset / Grid Size", datasets)
filtered_df = df if selected_dataset == "All" else df[df["dataset"] == selected_dataset]

focus_df = df[df["dataset"].str.startswith("215x215", na=False)]
if not focus_df.empty:
    st.subheader("215×215 Highlights")
    cols = st.columns(len(focus_df))
    for col, (_, row) in zip(cols, focus_df.iterrows()):
        col.metric(
            label=row["algorithm"],
            value=f"{int(row['explored_nodes']):,} nodes",
            delta=f"{int(row['path_length'])} steps",
        )

chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    fig_nodes = px.bar(
        filtered_df,
        x="algorithm",
        y="explored_nodes",
        color="dataset",
        barmode="group",
        title="Explored Nodes by Algorithm",
    )
    st.plotly_chart(fig_nodes, use_container_width=True)

with chart_col2:
    fig_path = px.bar(
        filtered_df,
        x="algorithm",
        y="path_length",
        color="dataset",
        barmode="group",
        title="Path Length (Steps) by Algorithm",
    )
    st.plotly_chart(fig_path, width="stretch")

st.subheader("Benchmark Table")
st.dataframe(filtered_df, width="stretch")

media_col1, media_col2 = st.columns(2)
with media_col1:
    if heatmap_path.exists():
        st.image(str(heatmap_path), caption="Search Congestion Heatmap", width="stretch")
with media_col2:
    if gif_path.exists():
        st.image(str(gif_path), caption="Algorithm Race GIF", width="stretch")

if json_path.exists():
    with st.expander("Inspect results_215.json"):
        st.json(json.loads(json_path.read_text(encoding="utf-8")))
frames_dir = base_dir / "race_frames"
frame_files = sorted(frames_dir.glob("frame_*.png")) if frames_dir.exists() else []

if frame_files:
    st.subheader("Interactive Race Replay (20 Frames)")
    frame_idx = st.slider(
        "Frame",
        min_value=0,
        max_value=len(frame_files) - 1,
        value=0,
    )
    st.image(
        str(frame_files[frame_idx]),
        caption=f"{frame_files[frame_idx].name} ({frame_idx + 1}/{len(frame_files)})",
        width="stretch"
    )
    render_algorithm_verdict(filtered_df)