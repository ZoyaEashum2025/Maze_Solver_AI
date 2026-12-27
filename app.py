import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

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
    st.plotly_chart(fig_path, use_container_width=True)

st.subheader("Benchmark Table")
st.dataframe(filtered_df, use_container_width=True)

media_col1, media_col2 = st.columns(2)
with media_col1:
    if heatmap_path.exists():
        st.image(str(heatmap_path), caption="Search Congestion Heatmap", use_container_width=True)
with media_col2:
    if gif_path.exists():
        st.image(str(gif_path), caption="Algorithm Race GIF", use_container_width=True)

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
        use_container_width=True,
    )