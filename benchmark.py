import csv
import random
import matplotlib.pyplot as plt
import numpy as np
from solver import (
    load_or_create_maze,
    find_valid_start_goal,
    run_algorithms,
    compare_heuristics,
)


def generate_maze(rows=51, cols=51, seed=42, braid_ratio=0.05):
    """Recursive Backtracker se odd-dimension maze banata hai (0 = Rasta, 1 = Deewar)."""
    if rows % 2 == 0:
        rows += 1
    if cols % 2 == 0:
        cols += 1

    rng = random.Random(seed)
    grid = np.ones((rows, cols), dtype=int)

    start_r, start_c = 1, 1
    grid[start_r, start_c] = 0
    stack = [(start_r, start_c)]

    while stack:
        r, c = stack[-1]
        candidates = []
        for dr, dc in [(-2, 0), (0, 2), (2, 0), (0, -2)]:
            nr, nc = r + dr, c + dc
            if 1 <= nr < rows - 1 and 1 <= nc < cols - 1 and grid[nr, nc] == 1:
                candidates.append((nr, nc, r + dr // 2, c + dc // 2))

        if candidates:
            nr, nc, wall_r, wall_c = rng.choice(candidates)
            grid[wall_r, wall_c] = 0
            grid[nr, nc] = 0
            stack.append((nr, nc))
        else:
            stack.pop()

    # Kuch inner walls khol kar alternate paths (loops) banayein
    inner_walls = []
    for r in range(2, rows - 2):
        for c in range(2, cols - 2):
            if grid[r, c] == 1:
                horiz_open = (grid[r, c - 1] == 0 and grid[r, c + 1] == 0)
                vert_open = (grid[r - 1, c] == 0 and grid[r + 1, c] == 0)
                if horiz_open ^ vert_open:
                    inner_walls.append((r, c))

    rng.shuffle(inner_walls)
    for r, c in inner_walls[: int(len(inner_walls) * braid_ratio)]:
        grid[r, c] = 0

    # Entrance aur Exit openings
    grid[1, 0] = 0
    grid[rows - 2, cols - 1] = 0
    return grid


def run_multi_size_benchmark(csv_path="benchmark_results.csv"):
    datasets = [
        ("25x25 (Generated)", generate_maze(25, 25, seed=10)),
        ("101x101 (Generated)", generate_maze(101, 101, seed=20)),
        ("215x215 (Dataset)", load_or_create_maze("maze.txt")),
    ]

    rows_out = []
    print("=" * 78)
    print("Dataset              | Algorithm | Explored | Path Len | Time (ms)")
    print("=" * 78)

    for label, grid in datasets:
        start, goal = find_valid_start_goal(grid)
        results = run_algorithms(grid, start, goal, heuristic_name="manhattan")
        for res in results:
            row = {
                "dataset": label,
                "grid_shape": "%dx%d" % grid.shape,
                "algorithm": res["name"],
                "explored_nodes": len(res["explored"]),
                "path_length": len(res["path"]),
                "time_ms": round(res["time_ms"], 4),
            }
            rows_out.append(row)
            print(
                "%-20s | %-9s | %-8d | %-8d | %.4f"
                % (
                    label,
                    res["name"],
                    row["explored_nodes"],
                    row["path_length"],
                    row["time_ms"],
                )
            )

    mode = "wb" if bytes is str else "w"
    kwargs = {} if bytes is str else {"newline": ""}
    with open(csv_path, mode, **kwargs) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "grid_shape",
                "algorithm",
                "explored_nodes",
                "path_length",
                "time_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    print("=" * 78)
    print("[SAVED] Benchmark CSV:", csv_path)
    return datasets[-1][1]


def save_congestion_heatmap(grid, out_path="congestion_heatmap.png"):
    start, goal = find_valid_start_goal(grid)
    results = run_algorithms(grid, start, goal, heuristic_name="manhattan")

    heat = np.zeros_like(grid, dtype=float)
    for res in results:
        for r, c in res["explored"]:
            heat[r, c] += 1.0

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(grid, cmap="gray_r")
    masked_heat = np.ma.masked_where(heat == 0, heat)
    im = ax.imshow(masked_heat, cmap="hot", alpha=0.8)
    ax.scatter([start[1]], [start[0]], color="lime", s=60, label="Start")
    ax.scatter([goal[1]], [goal[0]], color="cyan", marker="x", s=70, label="Goal")
    ax.set_title("Search Congestion Heatmap (All 5 Algorithms Combined)")
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Algorithms Visiting Cell")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print("[SAVED] Heatmap PNG:", out_path)


if __name__ == "__main__":
    main_grid = run_multi_size_benchmark()
    save_congestion_heatmap(main_grid)
    s, gl = find_valid_start_goal(main_grid)
    print("\nHeuristic Lab (215x215):")
    for h in compare_heuristics(main_grid, s, gl):
        print(h)