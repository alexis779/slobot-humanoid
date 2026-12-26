"""Hugging Face model and dataset locations for the four-panel walks."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

GENESIS_MODEL = "alexis779/supermimic-g1-velocity-bones-walk-genesis"
MUJOCO_MODEL = "alexis779/supermimic-g1-velocity-bones-walk-mujoco"
_LOCAL_MOTION = (
    Path(__file__).resolve().parents[3] / "supermimic" / "data" / "bones_walk"
)
MOTION_DATASET = (
    str(_LOCAL_MOTION)
    if (_LOCAL_MOTION / "root_quat_w.npy").is_file()
    else "alexis779/supermimic-motions-bones-walk"
)


def _local_dir(spec: str | Path) -> Path | None:
    path = Path(spec)
    if path.is_dir():
        return path
    return None


def model_dir(spec: str | Path) -> Path:
    """Return a checkpoint directory, downloading the Hub model when needed."""
    local = _local_dir(spec)
    if local is not None:
        return local
    return Path(snapshot_download(str(spec), repo_type="model"))


def dataset_dir(spec: str | Path) -> Path:
    """Return a motion-pack directory, downloading the Hub dataset when needed."""
    local = _local_dir(spec)
    if local is not None:
        return local
    return Path(snapshot_download(str(spec), repo_type="dataset"))
