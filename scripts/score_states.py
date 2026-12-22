"""Score a saved Genesis rollout with the tracking reward."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import reward_model  # noqa: E402


def main() -> None:
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    blob = np.load(src, allow_pickle=False)
    rep, targets = reward_model.load_reward()
    series = []
    with torch.no_grad():
        for index, name in enumerate(blob["names"]):
            total = 0.0
            curve = []
            last = torch.zeros(1, 29)
            steps = blob["states"].shape[0]
            for step in range(steps):
                state = torch.from_numpy(blob["states"][step, index]).view(1, -1)
                raw = torch.from_numpy(blob["actions"][step, index]).view(1, -1)
                command = torch.from_numpy(blob["commands"][step, index]).view(1, -1)
                total += reward_model.step_reward(rep, targets, state, raw, last, command)
                t = (step + 1) * 0.02
                if step % 10 == 0 or step == steps - 1:
                    curve.append([round(t, 2), round(total, 4)])
                last = raw
            series.append({"name": str(name), "total": total, "curve": curve})
            print(f"{name} reward {total:.2f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "seconds": float(blob["seconds"]),
                "bearing_deg": float(blob["bearing_deg"]),
                "sim": "genesis",
                "motion_frame": reward_model.FRAME,
                "reference": "held at frame 27596",
                "world_model": str(reward_model.CHECKPOINT),
                "series": series,
            }
        )
    )
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
