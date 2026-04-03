from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap


STATE_ALIASES = {
    "unknown": -1,
    "u": -1,
    "free": 0,
    "f": 0,
    "blocked": 1,
    "b": 1,
    "obstacle": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an animated exploration coverage heatmap GIF."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Path to a JSON file containing grid states over time.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("generated") / "exploration_coverage.gif",
        help="Where to write the GIF.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=6,
        help="Frames per second for the GIF.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Render a built-in demo sequence instead of reading an input file.",
    )
    return parser.parse_args()


def normalize_cell(value: int | str) -> int:
    if isinstance(value, str):
        normalized = STATE_ALIASES.get(value.strip().lower())
        if normalized is None:
            raise ValueError(f"Unsupported grid state label: {value!r}")
        return normalized
    if value in (-1, 0, 1):
        return int(value)
    raise ValueError(f"Unsupported grid state value: {value!r}")


def load_frames(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = payload["frames"] if isinstance(payload, dict) and "frames" in payload else payload
    if not frames:
        raise ValueError("Input must contain at least one frame.")

    normalized_frames = []
    first_shape: tuple[int, int] | None = None

    for step, frame in enumerate(frames):
        grid = [[normalize_cell(cell) for cell in row] for row in frame]
        array = np.array(grid, dtype=int)
        if array.ndim != 2:
            raise ValueError(f"Frame {step} is not a 2D grid.")
        if first_shape is None:
            first_shape = array.shape
        elif array.shape != first_shape:
            raise ValueError(
                f"Frame {step} shape {array.shape} does not match first frame {first_shape}."
            )
        normalized_frames.append(array)

    return np.stack(normalized_frames, axis=0)


def demo_frames(width: int = 28, height: int = 16, steps: int = 42) -> np.ndarray:
    blocked = {(5, 2), (5, 3), (5, 4), (5, 5), (10, 6), (11, 6), (12, 6), (13, 6), (15, 2), (15, 3), (15, 4)}
    blocked |= {(18, 10), (18, 11), (19, 11), (20, 11), (22, 4), (22, 5), (22, 6)}
    frontier_sources = [(2, 2), (2, 4), (2, 6), (2, 8)]

    frames = []
    known = np.full((height, width), -1, dtype=int)

    for x, y in blocked:
        known[y, x] = 1

    for step in range(steps):
        for source_x, source_y in frontier_sources:
            radius = 1 + step // 3
            for y in range(max(0, source_y - radius), min(height, source_y + radius + 1)):
                for x in range(max(0, source_x - radius), min(width, source_x + radius + 1)):
                    if abs(x - source_x) + abs(y - source_y) <= radius and (x, y) not in blocked:
                        known[y, x] = 0

        frames.append(known.copy())

    return np.stack(frames, axis=0)


def build_progress_map(frames: np.ndarray) -> tuple[np.ndarray, list[float]]:
    timestep_count, height, width = frames.shape
    progress = np.zeros((timestep_count, height, width), dtype=float)
    coverage = []

    seen = np.zeros((height, width), dtype=bool)
    blocked = frames[0] == 1

    for index, frame in enumerate(frames):
        seen |= frame != -1
        explored = seen & ~blocked
        progress[index] = np.where(frame == 1, -0.22, np.where(explored, (index + 1) / timestep_count, 0.0))
        traversable = np.count_nonzero(~blocked)
        coverage.append(float(np.count_nonzero(explored) / max(traversable, 1)))

    return progress, coverage


def render_animation(frames: np.ndarray, output_path: Path, fps: int) -> None:
    progress, coverage = build_progress_map(frames)
    cmap = LinearSegmentedColormap.from_list(
        "swarm_coverage",
        [
            (0.00, "#07111d"),
            (0.16, "#123456"),
            (0.42, "#1b6ca8"),
            (0.72, "#2fe0ff"),
            (1.00, "#e8feff"),
        ],
    )
    cmap.set_under("#2c1620")

    figure, axis = plt.subplots(figsize=(11, 6.6), dpi=120)
    figure.patch.set_facecolor("#02060d")
    axis.set_facecolor("#02060d")

    image = axis.imshow(progress[0], cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
    title = axis.set_title("", color="#e8f7ff", fontsize=18, pad=14, fontweight="bold")
    subtitle = axis.text(
        0.5,
        1.02,
        "",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        color="#89c8f5",
        fontsize=10,
    )

    axis.set_xticks(np.arange(-0.5, frames.shape[2], 1), minor=True)
    axis.set_yticks(np.arange(-0.5, frames.shape[1], 1), minor=True)
    axis.grid(which="minor", color="#0e2438", linewidth=0.6)
    axis.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    colorbar = figure.colorbar(image, ax=axis, fraction=0.028, pad=0.03)
    colorbar.set_label("Exploration progression", color="#cfeaff")
    colorbar.ax.tick_params(colors="#cfeaff")
    colorbar.outline.set_edgecolor("#234560")

    coverage_line = figure.text(
        0.125,
        0.04,
        "",
        color="#9befff",
        fontsize=11,
        family="DejaVu Sans",
    )

    def update(frame_index: int):
        image.set_data(progress[frame_index])
        title.set_text("Exploration Coverage Heatmap")
        subtitle.set_text(f"Timestep {frame_index + 1}/{frames.shape[0]}")
        coverage_line.set_text(f"Coverage: {coverage[frame_index] * 100:0.1f}%")
        return image, title, subtitle, coverage_line

    animation = FuncAnimation(
        figure,
        update,
        frames=frames.shape[0],
        interval=1000 / max(fps, 1),
        blit=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(figure)


def main() -> None:
    args = parse_args()

    if args.demo:
        frames = demo_frames()
    elif args.input:
        frames = load_frames(args.input)
    else:
        raise SystemExit("Provide --input PATH or use --demo.")

    render_animation(frames=frames, output_path=args.output, fps=args.fps)
    print(f"Saved animated heatmap to {args.output}")


if __name__ == "__main__":
    main()
