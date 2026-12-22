"""Score a fresh MuJoCo rollout of the four-panel controller.

The video log has no full state, so this repeats the same PD loop, bearing,
and cross-track command. Reward is the tracking reward on the real post-step
state, using the MuJoCo world-model representation. The motion reference stays
on the clip frame sampled at reset.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

if "huggingface_hub" not in sys.modules:
    try:
        import huggingface_hub  # noqa: F401
    except ModuleNotFoundError:
        import types

        hub = types.ModuleType("huggingface_hub")
        hub.HfApi = object
        hub.hf_hub_download = None
        hub.snapshot_download = None
        sys.modules["huggingface_hub"] = hub

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import record_mujoco as roll  # noqa: E402
import reward_model  # noqa: E402


def full_state(model, data, qadr, dadr) -> torch.Tensor:
    pelvis = model.body("pelvis").id
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, vel, 0)
    state = np.concatenate(
        (data.qpos[0:3], data.qpos[3:7], data.qpos[qadr], vel[3:6], vel[0:3], data.qvel[dadr])
    ).astype(np.float32)
    return torch.from_numpy(state).view(1, -1)


def rollout(actor, scale, offset, rep, targets, title: str) -> dict:
    model = roll._load_model()
    data = mujoco.MjData(model)
    joints = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        joints.append(name)
    qadr = np.array([model.jnt_qposadr[model.joint(name).id] for name in joints])
    dadr = np.array([model.jnt_dofadr[model.joint(name).id] for name in joints])
    kp = np.zeros(roll.ACTION_DIM)
    kv = np.zeros(roll.ACTION_DIM)
    effort = np.zeros(roll.ACTION_DIM)
    for i, name in enumerate(joints):
        _, stiffness, damping, limit, armature = roll._actuator(name)
        kp[i] = stiffness
        kv[i] = damping
        effort[i] = limit
        model.dof_armature[dadr[i]] = armature

    data.qpos[:] = 0.0
    data.qpos[2] = 0.76
    data.qpos[3] = 1.0
    data.qpos[qadr] = offset
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    origin = data.qpos[0:2].copy()
    last = torch.zeros(1, roll.ACTION_DIM)
    total = 0.0
    curve = []
    steps = int(round(roll.SECONDS / (roll.SIM_DT * roll.DECIMATION)))
    print(f"Scoring {title}", flush=True)
    with torch.no_grad():
        for step in range(steps):
            quat = data.qpos[3:7].copy()
            yaw = roll._yaw(quat)
            delta = data.qpos[0:2] - origin
            lat = -delta[0] * math.sin(roll.BEARING) + delta[1] * math.cos(roll.BEARING)
            wz = float(
                np.clip(
                    roll.HEADING_STIFFNESS * roll._wrap(roll.BEARING - yaw) + roll.CROSS_TRACK * (-lat),
                    -3.14,
                    3.14,
                )
            )
            pelvis = model.body("pelvis").id
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, vel, 1)
            obs = np.concatenate(
                (
                    data.qpos[2:3],
                    roll._quat_apply_inverse(quat, np.array([0.0, 0.0, -1.0])),
                    vel[3:6],
                    vel[0:3],
                    data.qpos[qadr],
                    data.qvel[dadr],
                )
            ).astype(np.float32)
            command = torch.tensor([[roll.SPEED, 0.0, wz]], dtype=torch.float32)
            raw = actor(torch.from_numpy(obs).view(1, 1, roll.OBS_DIM), command)
            target = raw.numpy().reshape(roll.ACTION_DIM) * scale + offset
            for _ in range(roll.DECIMATION):
                tau = kp * (target - data.qpos[qadr]) - kv * data.qvel[dadr]
                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[dadr] = np.clip(tau, -effort, effort)
                mujoco.mj_step(model, data)

            state = full_state(model, data, qadr, dadr)
            total += reward_model.step_reward(rep, targets, state, raw, last, command)
            t = (step + 1) * roll.SIM_DT * roll.DECIMATION
            if step % 10 == 0 or step == steps - 1:
                curve.append([round(t, 2), round(total, 4)])
            last = raw
            if step % 250 == 0 or step == steps - 1:
                print(f"t={t:.1f}s {title} reward {total:.2f} z={float(data.qpos[2]):.2f}", flush=True)
    return {"name": title, "total": total, "curve": curve}


def main() -> None:
    bearing = sys.argv[1]
    out = Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    roll.BEARING_DEG = float(bearing)
    roll.BEARING = math.radians(roll.BEARING_DEG)
    checkpoint = Path(roll.MUJOCO_BASE)
    reward_model.CHECKPOINT = checkpoint
    rep, targets = reward_model.load_reward()
    motion_time = reward_model.FRAME
    print(f"frozen motion frame {motion_time} bearing {bearing}", flush=True)

    series = []
    for path, title in (
        (Path(roll.GENESIS_BASE), "Genesis-trained"),
        (Path(roll.MUJOCO_BASE), "MuJoCo-trained"),
    ):
        actor, scale, offset = roll._load_actor_numpy(path)
        series.append(rollout(actor, scale, offset, rep, targets, title))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "seconds": roll.SECONDS,
                "bearing_deg": roll.BEARING_DEG,
                "sim": "mujoco",
                "motion_frame": motion_time,
                "reference": "held at the reset frame",
                "world_model": str(checkpoint),
                "series": series,
            }
        )
    )
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
