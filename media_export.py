import json
import os
import matplotlib.pyplot as plt
import numpy as np
from solver import load_or_create_maze, find_valid_start_goal, run_algorithms


def save_results_cache(results, start, goal, out_path="results_215.json"):
    payload = {
        "start": list(start),
        "goal": list(goal),
        "algorithms": [
            {
                "name": r["name"],
                "time_ms": r["time_ms"],
                "path": [list(p) for p in r["path"]],
                "explored": [list(e) for e in r["explored"]],
            }
            for r in results
        ],
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print("[SAVED] Cache JSON:", out_path)


def load_results_cache(cache_path="results_215.json"):
    with open(cache_path, "r") as f:
        payload = json.load(f)
    start = tuple(payload["start"])
    goal = tuple(payload["goal"])
    results = []
    for item in payload["algorithms"]:
        results.append({
            "name": item["name"],
            "time_ms": item["time_ms"],
            "path": [tuple(p) for p in item["path"]],
            "explored": [tuple(e) for e in item["explored"]],
        })
    return start, goal, results


def render_split_race_frames(grid, results, start, goal, out_dir="race_frames", num_frames=24):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    rows, cols = grid.shape
    n_algos = len(results)
    max_len = max(len(r["explored"]) for r in results) if results else 1

    saved_paths = []
    for frame_idx in range(num_frames):
        frac = float(frame_idx + 1) / float(num_frames)
        is_final = (frame_idx == num_frames - 1)

        fig, axes = plt.subplots(1, n_algos, figsize=(3.4 * n_algos, 3.8))
        if n_algos == 1:
            axes = [axes]

        for ax, res in zip(axes, results):
            canvas = np.zeros((rows, cols, 3), dtype=float)
            canvas[grid == 1] = [0.12, 0.12, 0.14]
            canvas[grid == 0] = [0.96, 0.96, 0.96]

            limit = int(len(res["explored"]) * frac)
            for r, c in res["explored"][:limit]:
                canvas[r, c] = [0.25, 0.65, 0.92]

            if is_final and res["path"]:
                for r, c in res["path"]:
                    canvas[r, c] = [0.12, 0.82, 0.32]

            sr, sc = start
            gr, gc = goal
            canvas[max(0, sr - 1):min(rows, sr + 2), max(0, sc - 1):min(cols, sc + 2)] = [0.0, 1.0, 0.2]
            canvas[max(0, gr - 1):min(rows, gr + 2), max(0, gc - 1):min(cols, gc + 2)] = [0.95, 0.2, 0.2]

            ax.imshow(canvas, interpolation="nearest")
            ax.set_title("%s\nExp: %d" % (res["name"], min(limit, len(res["explored"]))), fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

        step_label = int(max_len * frac)
        fig.suptitle("Algorithm Race (Progress: %d%% | ~%d nodes)" % (int(frac * 100), step_label), fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, 0.93])

        frame_path = os.path.join(out_dir, "frame_%02d.png" % frame_idx)
        plt.savefig(frame_path, dpi=130)
        plt.close(fig)
        saved_paths.append(frame_path)

    print("[SAVED] %d race frames in %s/" % (len(saved_paths), out_dir))
    return saved_paths


def try_build_gif(frame_paths, gif_path="maze_race.gif", duration_ms=180):
    try:
        from PIL import Image
        frames = [Image.open(p).convert("RGB") for p in frame_paths]
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
        )
        print("[SAVED] Animated GIF:", gif_path)
        return True
    except Exception as exc:
        print("[INFO] GIF skipped (%s); PNG frames are ready in race_frames/" % exc)
        return False


if __name__ == "__main__":
    grid = load_or_create_maze("maze.txt")
    start, goal = find_valid_start_goal(grid)
    results = run_algorithms(grid, start, goal, heuristic_name="manhattan")
    save_results_cache(results, start, goal, "results_215.json")
    frames = render_split_race_frames(grid, results, start, goal, out_dir="race_frames", num_frames=20)
    try_build_gif(frames, "maze_race.gif", duration_ms=180)