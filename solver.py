import heapq
import math
import os
import time
from collections import deque
import numpy as np


def load_or_create_maze(file_path="maze.txt"):
    """Dataset (.txt) load karta hai (0 = Rasta, 1 = Deewar)."""
    if os.path.exists(file_path):
        print("[INFO] Dataset file successfully loaded!")
        with open(file_path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        if " " in lines[0]:
            grid = np.array([[int(x) for x in line.split()] for line in lines], dtype=int)
        else:
            grid = np.array([[int(ch) for ch in line] for line in lines], dtype=int)
        return grid

    print("[WARNING] File nahi mili, demo maze.txt banayi ja rahi hai...")
    sample_grid = np.array([
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1],
        [1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],
        [1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ], dtype=int)
    np.savetxt(file_path, sample_grid, fmt="%d")
    return sample_grid


def find_valid_start_goal(grid):
    open_cells = list(zip(*np.where(grid == 0)))
    if len(open_cells) < 2:
        raise ValueError("Maze mein kaafi open paths (0) maujood nahi hain.")
    start = tuple(int(v) for v in open_cells[0])
    goal = tuple(int(v) for v in open_cells[-1])
    return start, goal


def get_neighbors(grid, pos, allow_diagonal=False):
    rows, cols = grid.shape
    r, c = pos
    directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    if allow_diagonal:
        directions.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])

    neighbors = []
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
            if dr != 0 and dc != 0:
                if grid[r + dr, c] == 1 or grid[r, c + dc] == 1:
                    continue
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


def heuristic(a, b, kind="manhattan"):
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if kind == "manhattan":
        return dr + dc
    if kind == "euclidean":
        return math.hypot(dr, dc)
    if kind == "chebyshev":
        return max(dr, dc)
    raise ValueError("Unknown heuristic: " + str(kind))


def _now():
    try:
        return time.perf_counter()
    except AttributeError:
        return time.clock()


def bfs(grid, start, goal, allow_diagonal=False):
    queue = deque([start])
    visited = {start}
    parent = {}
    explored = []

    while queue:
        curr = queue.popleft()
        explored.append(curr)
        if curr == goal:
            break
        for nxt in get_neighbors(grid, curr, allow_diagonal=allow_diagonal):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = curr
                queue.append(nxt)
    return reconstruct_path(parent, start, goal), explored


def dfs(grid, start, goal, allow_diagonal=False):
    stack = [start]
    visited = {start}
    parent = {}
    explored = []

    while stack:
        curr = stack.pop()
        explored.append(curr)
        if curr == goal:
            break
        for nxt in get_neighbors(grid, curr, allow_diagonal=allow_diagonal):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = curr
                stack.append(nxt)
    return reconstruct_path(parent, start, goal), explored


def dijkstra(grid, start, goal, allow_diagonal=False):
    pq = [(0.0, start)]
    cost_so_far = {start: 0.0}
    parent = {}
    closed = set()
    explored = []

    while pq:
        curr_cost, curr = heapq.heappop(pq)
        if curr in closed:
            continue
        closed.add(curr)
        explored.append(curr)
        if curr == goal:
            break

        for nxt in get_neighbors(grid, curr, allow_diagonal=allow_diagonal):
            if nxt in closed:
                continue
            step_cost = math.hypot(nxt[0] - curr[0], nxt[1] - curr[1])
            new_cost = curr_cost + step_cost
            if new_cost < cost_so_far.get(nxt, float("inf")):
                cost_so_far[nxt] = new_cost
                parent[nxt] = curr
                heapq.heappush(pq, (new_cost, nxt))
    return reconstruct_path(parent, start, goal), explored


def greedy_bfs(grid, start, goal, heuristic_name="manhattan", allow_diagonal=False):
    pq = [(heuristic(start, goal, heuristic_name), start)]
    visited = {start}
    parent = {}
    explored = []

    while pq:
        _, curr = heapq.heappop(pq)
        explored.append(curr)
        if curr == goal:
            break
        for nxt in get_neighbors(grid, curr, allow_diagonal=allow_diagonal):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = curr
                heapq.heappush(pq, (heuristic(nxt, goal, heuristic_name), nxt))
    return reconstruct_path(parent, start, goal), explored


def astar(grid, start, goal, heuristic_name="manhattan", allow_diagonal=False):
    open_heap = [(heuristic(start, goal, heuristic_name), 0.0, start)]
    g_score = {start: 0.0}
    parent = {}
    closed = set()
    explored = []

    while open_heap:
        _, g_curr, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        explored.append(curr)
        if curr == goal:
            break

        for nxt in get_neighbors(grid, curr, allow_diagonal=allow_diagonal):
            if nxt in closed:
                continue
            step_cost = math.hypot(nxt[0] - curr[0], nxt[1] - curr[1])
            tentative_g = g_curr + step_cost
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                parent[nxt] = curr
                f_score = tentative_g + heuristic(nxt, goal, heuristic_name)
                heapq.heappush(open_heap, (f_score, tentative_g, nxt))
    return reconstruct_path(parent, start, goal), explored


def run_algorithms(grid, start, goal, heuristic_name="manhattan", allow_diagonal=False):
    specs = [
        ("BFS", lambda g, s, gl: bfs(g, s, gl, allow_diagonal=allow_diagonal)),
        ("DFS", lambda g, s, gl: dfs(g, s, gl, allow_diagonal=allow_diagonal)),
        ("Dijkstra", lambda g, s, gl: dijkstra(g, s, gl, allow_diagonal=allow_diagonal)),
        ("Greedy", lambda g, s, gl: greedy_bfs(g, s, gl, heuristic_name=heuristic_name, allow_diagonal=allow_diagonal)),
        ("A*", lambda g, s, gl: astar(g, s, gl, heuristic_name=heuristic_name, allow_diagonal=allow_diagonal)),
    ]
    results = []
    for name, fn in specs:
        t0 = _now()
        path, explored = fn(grid, start, goal)
        t1 = _now()
        results.append({
            "name": name,
            "path": path,
            "explored": explored,
            "time_ms": (t1 - t0) * 1000.0,
        })
    return results


def compare_heuristics(grid, start, goal, allow_diagonal=False):
    rows = []
    for h_name in ("manhattan", "euclidean", "chebyshev"):
        t0 = _now()
        path, explored = astar(grid, start, goal, heuristic_name=h_name, allow_diagonal=allow_diagonal)
        t1 = _now()
        rows.append({
            "heuristic": h_name,
            "explored": len(explored),
            "path_length": len(path),
            "time_ms": round((t1 - t0) * 1000.0, 4),
        })
    return rows