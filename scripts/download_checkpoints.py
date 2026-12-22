"""Prefetch the Hugging Face models and dataset used by the four-panel videos."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slobot_humanoid.hub import (  # noqa: E402
    GENESIS_MODEL,
    MOTION_DATASET,
    MUJOCO_MODEL,
    dataset_dir,
    model_dir,
)


def main() -> None:
    for repo in (GENESIS_MODEL, MUJOCO_MODEL):
        print(f"{repo}: {model_dir(repo)}")
    print(f"{MOTION_DATASET}: {dataset_dir(MOTION_DATASET)}")


if __name__ == "__main__":
    main()
