"""Rotate yaw ≈ -90° walk clips by 180° so headings sit near +90°.

A clip is rotated when the circular mean of its pelvis yaw is negative.
World xy, the root quaternion, and world linear and angular velocity are
rotated about +Z. Joint trajectories stay in the body frame.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

_FIELDS = (
    "joint_pos",
    "joint_vel",
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
)


def yaw_wxyz(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def circular_mean(yaw: np.ndarray) -> float:
    return float(np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean()))


def rotate_yaw_180(arrays: dict[str, np.ndarray], start: int, end: int) -> None:
    """Apply a world yaw of 180° to frames ``[start, end)`` in place."""
    pos = arrays["root_pos_w"][start:end]
    pos[:, 0] *= -1.0
    pos[:, 1] *= -1.0

    quat = arrays["root_quat_w"][start:end]
    # q_yaw(180°) * q, with q_yaw = (0, 0, 0, 1) in wxyz.
    rotated = np.stack([-quat[:, 3], -quat[:, 2], quat[:, 1], quat[:, 0]], axis=-1)
    rotated /= np.linalg.norm(rotated, axis=-1, keepdims=True)
    arrays["root_quat_w"][start:end] = rotated

    lin = arrays["root_lin_vel_w"][start:end]
    lin[:, 0] *= -1.0
    lin[:, 1] *= -1.0

    ang = arrays["root_ang_vel_w"][start:end]
    ang[:, 0] *= -1.0
    ang[:, 1] *= -1.0


def transform_pack(src: Path, dst: Path) -> dict[str, int | float]:
    src = Path(src)
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    names = json.loads((src / "motion_names.json").read_text())
    ends = np.load(src / "motion_ends.npy")
    starts = np.concatenate([[0], ends[:-1]])
    arrays = {name: np.load(src / f"{name}.npy").copy() for name in _FIELDS}

    rotated = []
    for name, start, end in zip(names, starts, ends, strict=True):
        mean = circular_mean(yaw_wxyz(arrays["root_quat_w"][start:end]))
        if mean < 0.0:
            rotate_yaw_180(arrays, int(start), int(end))
            rotated.append(name)

    for name in _FIELDS:
        np.save(dst / f"{name}.npy", arrays[name])
    for name in ("fps.npy", "motion_ends.npy", "joint_names.json", "motion_names.json"):
        shutil.copy2(src / name, dst / name)

    manifest = json.loads((src / "manifest.json").read_text())
    manifest["yaw_align"] = {
        "rule": "rotate clips whose circular-mean pelvis yaw is negative by 180 deg about world Z",
        "rotated_clips": len(rotated),
        "kept_clips": len(names) - len(rotated),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    readme = (src / "README.md").read_text() if (src / "README.md").exists() else ""
    note = (
        "\nClips whose circular-mean pelvis yaw was negative were rotated by "
        "180 deg about world Z, so headings sit near +90 deg.\n"
    )
    if "rotated by 180 deg" not in readme:
        readme = readme.rstrip() + "\n" + note
    (dst / "README.md").write_text(readme)
    if (src / ".gitattributes").exists():
        shutil.copy2(src / ".gitattributes", dst / ".gitattributes")

    yaw = np.degrees(yaw_wxyz(arrays["root_quat_w"]))
    return {
        "clips": len(names),
        "rotated": len(rotated),
        "kept": len(names) - len(rotated),
        "yaw_min": float(yaw.min()),
        "yaw_max": float(yaw.max()),
        "yaw_median": float(np.median(yaw)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    stats = transform_pack(args.src, args.dst)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
