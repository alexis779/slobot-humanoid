"""Plot cumulative tracking reward from one or more score json files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    out = Path(sys.argv[1])
    sources = [Path(item) for item in sys.argv[2:]]
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    fig, axis = plt.subplots(figsize=(8, 4.5))
    bearing = None
    for source in sources:
        report = json.loads(source.read_text())
        bearing = report["bearing_deg"]
        sim = report["sim"]
        for series in report["series"]:
            times = [point[0] for point in series["curve"]]
            values = [point[1] for point in series["curve"]]
            axis.plot(times, values, label=f"{sim} sim, {series['name']}")
    axis.set_xlabel("time (s)")
    axis.set_ylabel("cumulative reward")
    axis.set_title(f"Cumulative tracking reward, bearing {bearing:g} deg")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(out)


if __name__ == "__main__":
    main()
