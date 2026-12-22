"""Plot pelvis x-y from the four-panel jsonl logs."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def _series(path: Path) -> dict[str, list[tuple[float, float]]]:
    series: dict[str, list[tuple[float, float]]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "modes" in row:
            for mode in row["modes"]:
                series.setdefault(mode["name"], []).append((mode["x"], mode["y"]))
        else:
            series.setdefault(row["name"], []).append((row["x"], row["y"]))
    return series


def main() -> None:
    bearing = sys.argv[1]
    genesis_log = Path(sys.argv[2])
    mujoco_log = Path(sys.argv[3])
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "artifacts" / f"trajectories-{bearing}.png"
    cross_track = sys.argv[5] if len(sys.argv) > 5 else "on"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    bearing_rad = math.radians(float(bearing))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=False, sharey=False)
    for axis, title, path in (
        (axes[0], "Genesis sim", genesis_log),
        (axes[1], "MuJoCo sim", mujoco_log),
    ):
        reach = 1.0
        for name, points in _series(path).items():
            xs, ys = zip(*points)
            axis.plot(xs, ys, label=name)
            reach = max(reach, max(math.hypot(x, y) for x, y in points))
        axis.plot(
            [0.0, reach * math.cos(bearing_rad)],
            [0.0, reach * math.sin(bearing_rad)],
            linestyle=":",
            color="0.2",
            linewidth=1.6,
            label="bearing",
        )
        axis.set_title(title)
        axis.set_xlabel("x (m)")
        axis.set_ylabel("y (m)")
        axis.set_aspect("equal", adjustable="datalim")
        axis.legend()
        axis.grid(True, alpha=0.3)
    fig.suptitle(f"Pelvis trajectory, bearing {bearing} deg, 20 s, cross-track {cross_track}")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(out)


if __name__ == "__main__":
    main()
