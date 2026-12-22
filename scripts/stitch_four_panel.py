"""Stack Genesis sim above MuJoCo sim. Left is Genesis-trained, right is MuJoCo-trained."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    genesis_left, genesis_right, mujoco_left, mujoco_right, out = map(Path, sys.argv[1:6])
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(genesis_left),
            "-i",
            str(genesis_right),
            "-i",
            str(mujoco_left),
            "-i",
            str(mujoco_right),
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bot];[top][bot]vstack=inputs=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-an",
            str(out),
        ],
        check=True,
    )
    print(out)


if __name__ == "__main__":
    main()
