"""Tracking reward on a real rollout, without building the mjlab training env.

The motion pack is the Hugging Face dataset ``alexis779/supermimic-motions-bones-walk``. The reference stays on
frame 27596, the frame the earlier MuJoCo reward measurement held.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import mujoco
import numpy as np
import torch

if "huggingface_hub" not in sys.modules:
    try:
        import huggingface_hub  # noqa: F401
    except ModuleNotFoundError:
        hub = types.ModuleType("huggingface_hub")
        hub.HfApi = object
        hub.hf_hub_download = None
        hub.snapshot_download = None
        sys.modules["huggingface_hub"] = hub

ROOT = Path(__file__).resolve().parents[1]

from slobot_humanoid.g1.config import g1_xml  # noqa: E402
from supermimic.envs.motion_clip import MotionClip  # noqa: E402
from supermimic.representations import create_representation  # noqa: E402
from supermimic.runners.run_config import load_runner_cfg  # noqa: E402

G1_XML = g1_xml()
from slobot_humanoid.hub import MOTION_DATASET, MUJOCO_MODEL, dataset_dir, model_dir  # noqa: E402

MOTION = dataset_dir(__import__("os").environ.get("MOTION", MOTION_DATASET))
CHECKPOINT = model_dir(__import__("os").environ.get("MUJOCO_BASE", MUJOCO_MODEL))
FRAME = 27596
SOFT_LIMIT_FACTOR = 0.9


def _soft_limits(joint_names: list[str]) -> torch.Tensor:
    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    rows = []
    for name in joint_names:
        joint_id = model.joint(name).id
        lo, hi = model.jnt_range[joint_id]
        mean = 0.5 * (lo + hi)
        rows.append(
            (
                mean + (lo - mean) * SOFT_LIMIT_FACTOR,
                mean + (hi - mean) * SOFT_LIMIT_FACTOR,
            )
        )
    return torch.tensor(rows, dtype=torch.float32)


def load_reward():
    checkpoint = model_dir(CHECKPOINT)
    motion = dataset_dir(MOTION)
    world_model = torch.load(checkpoint / "world_model.pt", map_location="cpu", weights_only=False)
    offset = world_model["dynamics"]["action_offset"].flatten().float()
    cfg = load_runner_cfg(json.loads((checkpoint / "run_config.json").read_text()))
    clip = MotionClip(motion, G1_XML, device="cpu")
    rep = create_representation(
        cfg.representation,
        71,
        29,
        0.02,
        4,
        offset,
        actor_obs_mode=cfg.actor_obs,
    )
    rep._soft_joint_pos_limits = _soft_limits(clip.joint_names)
    rep.fk = clip.fk
    rep.eval()
    times = torch.tensor([FRAME])
    targets = tuple(value.detach().clone() for value in clip.body_state(times))
    return rep, targets


def step_reward(rep, targets, state, raw, last, command) -> float:
    aux = rep.extract_aux_state(state)
    represented = rep.represent(state)
    reward = rep.compute_wm_reward_from_reference(
        represented,
        aux,
        rep.joint_state(represented),
        raw,
        last,
        *targets,
        velocity_cmd=command,
    )
    return float(reward[0])
