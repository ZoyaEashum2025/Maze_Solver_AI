import os
import time
from collections import deque
from heapq import heappop, heappush
import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# 1. DATASET LOADING & FALLBACK GENERATOR
# ==========================================
def load_or_create_maze(file_path="maze.txt"):
    """Dataset (.txt) load karta hai (0 = Rasta, 1 = Deewar)."""
    if os.path.exists(file_path):
        print("[INFO] Dataset file successfully loaded!")
        # Kuch dataset files mein spaces hote hain aur kuch mein nahi, dono handle honge
        with open(file_path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        if " " in lines[0]:
            grid = np.array([[int(x) for x in line.split()] for line in lines], dtype=int)
        else:
            grid = np.array([[int(ch) for ch in line] for line in lines], dtype=int)
        return grid
    else:
        print("[WARNING] File nahi mili, demo maze.txt banayi ja rahi hai...")
        sample_grid = np.array([
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1],
            [1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],
            [1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
            [1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1],
            [1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ], dtype=int)
        np.savetxt(file_path, sample_grid, fmt="%d")
        return sample_grid


def find_valid_start_goal(grid):
    """Grid mein pehla open cell (Start) aur aakhri open cell (Goal) dhoondta hai."""
    open_cells = list(zip(*np.where(grid == 0)))
    if len(open_cells) < 2:
        raise ValueError("Maze mein kaafi open paths (0) maujood nahi hain.")
    return open_cells[0], open_cells[-1]


def get_neighbors(grid, pos):
    rows, cols = grid.shape
    r, c = pos
    # Up, Right, Down, Left
    directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    neighbors = []
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
            neighbors.append((nr, nc))
    return neighbors


def reconstruct_path(parent, start, goal):
    if goal not in parent and start != goal:
        return []
    path = []
    curr = goal
    while curr != start:
        path.append(curr)
        curr = parent[curr]
    path.append(start)
    path.reverse()
    return path


# ==========================================
# 2. SEARCH ALGORITHMS (BFS, DFS, A*)
# ==========================================
def bfs(grid, start, goal):
    queue = deque([start])
    visited = {start}
    parent = {}
    explored_nodes = []

    while queue:
        curr = queue.popleft()
        explored_nodes.append(curr)
        if curr == goal:
            break
        for nxt in get_neighbors(grid, curr):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = curr
                queue.append(nxt)

    return reconstruct_path(parent, start, goal), explored_nodes


def dfs(grid, start, goal):
    stack = [start]
    visited = {start}
    parent = {}
    explored_nodes = []

    while stack:
        curr = stack.pop()
        explored_nodes.append(curr)
        if curr == goal:
            break
        for nxt in get_neighbors(grid, curr):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = curr
                stack.append(nxt)

    return reconstruct_path(parent, start, goal), explored_nodes


def manhattan_heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(grid, start, goal):
    open_heap = [(manhattan_heuristic(start, goal), 0, start)]
    g_score = {start: 0}
    parent = {}
    closed = set()
    explored_nodes = []

    while open_heap:
        _, g_curr, curr = heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        explored_nodes.append(curr)

        if curr == goal:
            break

        for nxt in get_neighbors(grid, curr):
            if nxt in closed:
                continue
            tentative_g = g_curr + 1
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                parent[nxt] = curr
                f_score = tentative_g + manhattan_heuristic(nxt, goal)
                heappush(open_heap, (f_score, tentative_g, nxt))

    return reconstruct_path(parent, start, goal), explored_nodes


# ==========================================
# 3. VISUALIZATION & COMPARISON CHARTS
# ==========================================
def animate_algorithms(grid, results, start, goal):
    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))

    for res in results:
        name = res["name"]
        explored = res["explored"]
        path = res["path"]

        ax.clear()
        ax.imshow(grid, cmap="binary")
        ax.scatter([start[1]], [start[0]], color="lime", marker="o", s=70, zorder=5, label="Start")
        ax.scatter([goal[1]], [goal[0]], color="red", marker="x", s=80, zorder=5, label="Goal")
        ax.set_xticks([])
        ax.set_yticks([])

        # Batch size: 215x215 maze mein 25,000+ nodes hain, isliye har 150 nodes par frame update hoga
        step_size = max(1, len(explored) // 60)

        for i in range(0, len(explored), step_size):
            chunk = explored[i:i + step_size]
            ys = [p[0] for p in chunk]
            xs = [p[1] for p in chunk]
            ax.scatter(xs, ys, color="deepskyblue", s=4, alpha=0.45)

            # Current active node (head) ko highlight karein
            curr = chunk[-1]
            head = ax.scatter([curr[1]], [curr[0]], color="orange", s=35, zorder=4)
            ax.set_title(name + " Searching... | Checked: " + str(min(i + step_size, len(explored))) + " / " + str(len(explored)))
            plt.pause(0.01)
            head.remove()

        # Goal milne ke baad final green path draw karein
        if path:
            py = [p[0] for p in path]
            px = [p[1] for p in path]
            ax.plot(px, py, color="limegreen", linewidth=2.5, zorder=6, label="Final Path")

        ax.set_title(name + " Completed! | Explored: " + str(len(explored)) + " | Steps: " + str(len(path)))
        ax.legend(loc="upper right", fontsize=8)
        plt.pause(1.2)

    plt.ioff()
    plt.show()
    plt.close(fig)
    

def visualize_all(grid, results, start, goal):
    # Window 1: Maze Paths & Explored Area Comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle("AI Maze Solver: BFS vs DFS vs A* Visual Comparison", fontsize=14, fontweight="bold")

    colors = {"BFS": "#1f77b4", "DFS": "#ff7f0e", "A*": "#2ca02c"}

    for ax, res in zip(axes, results):
        name = res["name"]
        path = res["path"]
        explored = res["explored"]

        # Base Maze (White = Path, Black = Wall)
        ax.imshow(grid, cmap="binary")

        # Explored cells ko light shade mein dikhayein
        if explored:
            ex_y = [p[0] for p in explored]
            ex_x = [p[1] for p in explored]
            ax.scatter(ex_x, ex_y, c="#add8e6", s=18, alpha=0.6, label="Explored Nodes")

        # Final Path ko dark line mein dikhayein
        if path:
            py = [p[0] for p in path]
            px = [p[1] for p in path]
            ax.plot(px, py, color=colors[name], linewidth=2.5, label="Final Path")

        # Start aur Goal markers
        ax.scatter([start[1]], [start[0]], color="green", marker="o", s=80, zorder=5, label="Start")
        ax.scatter([goal[1]], [goal[0]], color="red", marker="x", s=90, zorder=5, label="Goal")

        ax.set_title(
      name + " | Explored: " + str(len(explored)) + " | Steps: " + str(len(path)),
            fontsize=10,
            fontweight="bold"
        )
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].legend(loc="upper right", fontsize=8)
    plt.tight_layout()

    # Window 2: Performance Bar Charts (Explored Nodes vs Path Length)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig2.suptitle("Algorithm Efficiency Metrics", fontsize=13, fontweight="bold")

    names = [r["name"] for r in results]
    explored_counts = [len(r["explored"]) for r in results]
    path_lengths = [len(r["path"]) for r in results]
    bar_colors = [colors[n] for n in names]

    ax1.bar([0, 1, 2], explored_counts, width=0.5)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(names)
    ax1.set_title("Total Nodes Explored")
    ax1.set_ylabel("Number of Cells")

    ax2.bar([0, 1, 2], path_lengths, width=0.5)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(names)
    ax2.set_title("Path Length")
    ax2.set_ylabel("Steps")

    plt.tight_layout()
    fig2.subplots_adjust(top=0.82)
    plt.show()


# ==========================================
# 4. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # Dataset file ka naam yahan set karein
    DATASET_FILE = "maze.txt"

    grid = load_or_create_maze(DATASET_FILE)
    start, goal = find_valid_start_goal(grid)

    print("Maze Size:", grid.shape)
    print("Start:", start, "| Goal:", goal)

    algorithms = [("BFS", bfs), ("DFS", dfs), ("A*", astar)]
    results = []

    print("=" * 68)
    print("Algorithm | Explored Nodes | Path Length | Time (ms)")
    print("=" * 68)

    for name, algo_func in algorithms:
        try:
            t0 = time.perf_counter()
        except AttributeError:
            t0 = time.clock()

        path, explored = algo_func(grid, start, goal)

        try:
            t1 = time.perf_counter()
        except AttributeError:
            t1 = time.clock()

        elapsed_ms = (t1 - t0) * 1000
        results.append({
            "name": name,
            "path": path,
            "explored": explored,
            "time_ms": elapsed_ms
        })
        print(name, len(explored), len(path), round(elapsed_ms, 4))

    print("=" * 68 + "\n")

    # Graphs aur Maze Visualization dikhayein
    animate_algorithms(grid, results, start, goal)
    visualize_all(grid, results, start, goal)