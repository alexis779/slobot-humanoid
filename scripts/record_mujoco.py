"""Record Genesis-trained and MuJoCo-trained bases in MuJoCo. CROSS_TRACK defaults to 0.3."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slobot_humanoid.actor import load_actor as _load_actor  # noqa: E402
from slobot_humanoid.overlay import overlay  # noqa: E402

from slobot_humanoid.hub import GENESIS_MODEL, MUJOCO_MODEL  # noqa: E402

GENESIS_BASE = __import__("os").environ.get("GENESIS_BASE", GENESIS_MODEL)
MUJOCO_BASE = __import__("os").environ.get("MUJOCO_BASE", MUJOCO_MODEL)
from slobot_humanoid.g1.config import g1_xml  # noqa: E402

XML = g1_xml()
OUT_GENESIS = Path("mujoco-sim-genesis-trained.mp4")
OUT_MUJOCO = Path("mujoco-sim-mujoco-trained.mp4")
LOG = Path("mujoco.jsonl")
SECONDS = 20.0
SPEED = 0.6
BEARING_DEG = -99.0
BEARING = math.radians(BEARING_DEG)
HEADING_STIFFNESS = 0.5
CROSS_TRACK = float(__import__("os").environ.get("CROSS_TRACK", "0.3"))
FALL_Z = 0.40
SIM_DT = 0.005
DECIMATION = 4
FPS = 25
PANEL = (640, 360)
OBS_DIM = 68
GOAL_DIM = 3
LATENT_DIM = 32
ACTION_DIM = 29
HIDDEN = (2048, 1024, 512, 256)
NORM_EPS = 1e-2

_NATURAL_FREQ = 10 * 2.0 * math.pi
_DAMPING_RATIO = 2.0


def _reflected_inertia(rotor_inertia, gear_ratio) -> float:
    return (
        rotor_inertia[0] * (gear_ratio[1] * gear_ratio[2]) ** 2
        + rotor_inertia[1] * gear_ratio[2] ** 2
        + rotor_inertia[2]
    )


def _pd(armature: float) -> tuple[float, float]:
    stiffness = armature * _NATURAL_FREQ**2
    damping = 2.0 * _DAMPING_RATIO * armature * _NATURAL_FREQ
    return stiffness, damping


_A5020 = _reflected_inertia((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16))
_A7520_14 = _reflected_inertia((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22))
_A7520_22 = _reflected_inertia((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5))
_A4010 = _reflected_inertia((0.068e-4, 0.0, 0.0), (1, 5, 5))
_S5020, _D5020 = _pd(_A5020)
_S7520_14, _D7520_14 = _pd(_A7520_14)
_S7520_22, _D7520_22 = _pd(_A7520_22)
_S4010, _D4010 = _pd(_A4010)
ACTUATORS = (
    (re.compile(r".*(?:elbow|shoulder_pitch|shoulder_roll|shoulder_yaw|wrist_roll)_joint"), _S5020, _D5020, 25.0, _A5020),
    (re.compile(r"(?:.*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint)"), _S7520_14, _D7520_14, 88.0, _A7520_14),
    (re.compile(r"(?:.*_hip_roll_joint|.*_knee_joint)"), _S7520_22, _D7520_22, 139.0, _A7520_22),
    (re.compile(r".*_wrist_(?:pitch|yaw)_joint"), _S4010, _D4010, 5.0, _A4010),
    (re.compile(r"waist_(?:pitch|roll)_joint"), _S5020 * 2, _D5020 * 2, 50.0, _A5020 * 2),
    (re.compile(r".*_ankle_(?:pitch|roll)_joint"), _S5020 * 2, _D5020 * 2, 50.0, _A5020 * 2),
)


def _actuator(name: str):
    matches = [item for item in ACTUATORS if item[0].fullmatch(name)]
    if len(matches) != 1:
        raise KeyError(name)
    return matches[0]


def _mlp(input_dim: int, hidden: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = input_dim
    for hidden_dim in hidden:
        layers += [nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
        width = hidden_dim
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


class _Norm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("_mean", torch.zeros(1, dim))
        self.register_buffer("_var", torch.ones(1, dim))
        self.register_buffer("_std", torch.ones(1, dim))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return (value - self._mean) / (self._std + NORM_EPS)


class WalkActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs_normalizer = _Norm(OBS_DIM)
        self.goal_normalizers = nn.ModuleDict({"motion": _Norm(640), "velocity": _Norm(GOAL_DIM)})
        self.encoders = nn.ModuleDict(
            {"motion": _mlp(640, HIDDEN, LATENT_DIM), "velocity": _mlp(GOAL_DIM, HIDDEN, LATENT_DIM)}
        )
        self.decoder = _mlp(LATENT_DIM + OBS_DIM, HIDDEN, ACTION_DIM)

    def forward(self, history: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        latent = torch.tanh(self.encoders["velocity"](self.goal_normalizers["velocity"](command)))
        proprio = self.obs_normalizer(history).flatten(start_dim=1)
        return self.decoder(torch.cat((latent, proprio), dim=-1))


def _quat_apply(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    w = quat[0]
    xyz = quat[1:]
    t = 2.0 * np.cross(xyz, vec)
    return vec + w * t + np.cross(xyz, t)


def _quat_apply_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return _quat_apply(np.array([quat[0], -quat[1], -quat[2], -quat[3]]), vec)


def _yaw(quat: np.ndarray) -> float:
    forward = _quat_apply(quat, np.array([1.0, 0.0, 0.0]))
    return math.atan2(forward[1], forward[0])


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _load_actor_numpy(checkpoint: Path):
    actor, scale, offset = _load_actor(checkpoint)
    return actor, scale.numpy(), offset.numpy()


def _load_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(XML))
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    floor.rgba = [0.55, 0.62, 0.70, 1.0]
    light = spec.worldbody.add_light()
    light.name = "sun"
    light.pos = [0.0, 0.0, 4.0]
    light.dir = [-0.4, 0.3, -1.0]
    light.diffuse = [0.8, 0.8, 0.8]
    light.ambient = [0.3, 0.3, 0.3]
    model = spec.compile()
    model.opt.timestep = SIM_DT
    model.opt.iterations = 10
    model.opt.ls_iterations = 20
    model.vis.headlight.ambient[:] = 0.4
    model.vis.headlight.diffuse[:] = 0.6
    return model


def _overlay(rgb: np.ndarray, title: str, t: float, heading_deg: float, z: float, wz_error: float) -> np.ndarray:
    return overlay(rgb, "MuJoCo sim", title, t, heading_deg, z, wz_error, BEARING_DEG, CROSS_TRACK != 0.0)


def _encoder(path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{PANEL[0]}x{PANEL[1]}", "-r", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


def _rollout(checkpoint: Path, title: str, out: Path) -> list[dict]:
    actor, scale, offset = _load_actor_numpy(checkpoint)
    model = _load_model()
    data = mujoco.MjData(model)
    joints = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        joints.append(name)
    qadr = np.array([model.jnt_qposadr[model.joint(name).id] for name in joints])
    dadr = np.array([model.jnt_dofadr[model.joint(name).id] for name in joints])
    kp = np.zeros(ACTION_DIM)
    kv = np.zeros(ACTION_DIM)
    effort = np.zeros(ACTION_DIM)
    for i, name in enumerate(joints):
        _, stiffness, damping, limit, armature = _actuator(name)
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

    pelvis = model.body("pelvis").id
    origin = data.qpos[0:2].copy()
    renderer = mujoco.Renderer(model, height=PANEL[1], width=PANEL[0])
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.distance = 2.4
    camera.azimuth = 140
    camera.elevation = -18
    encoder = _encoder(out)
    render_every = max(1, round(1.0 / (FPS * SIM_DT * DECIMATION)))
    rows = []
    fell_at = None
    print(f"Recording {title}", flush=True)
    steps = int(round(SECONDS / (SIM_DT * DECIMATION)))
    try:
        with torch.no_grad():
            for step in range(steps):
                quat = data.qpos[3:7].copy()
                yaw = _yaw(quat)
                delta = data.qpos[0:2] - origin
                lat = -delta[0] * math.sin(BEARING) + delta[1] * math.cos(BEARING)
                wz = float(np.clip(HEADING_STIFFNESS * _wrap(BEARING - yaw) + CROSS_TRACK * (-lat), -3.14, 3.14))
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, vel, 1)
                obs = np.concatenate(
                    (
                        data.qpos[2:3],
                        _quat_apply_inverse(quat, np.array([0.0, 0.0, -1.0])),
                        vel[3:6],
                        vel[0:3],
                        data.qpos[qadr],
                        data.qvel[dadr],
                    )
                ).astype(np.float32)
                command = torch.tensor([[SPEED, 0.0, wz]], dtype=torch.float32)
                raw = actor(torch.from_numpy(obs).view(1, 1, OBS_DIM), command).numpy().reshape(ACTION_DIM)
                target = raw * scale + offset
                for _ in range(DECIMATION):
                    tau = kp * (target - data.qpos[qadr]) - kv * data.qvel[dadr]
                    data.qfrc_applied[:] = 0.0
                    data.qfrc_applied[dadr] = np.clip(tau, -effort, effort)
                    mujoco.mj_step(model, data)

                t = (step + 1) * SIM_DT * DECIMATION
                z = float(data.qpos[2])
                yaw_deg = math.degrees(_yaw(data.qpos[3:7]))
                delta = data.qpos[0:2] - origin
                lat = float(-delta[0] * math.sin(BEARING) + delta[1] * math.cos(BEARING))
                vel_after = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, vel_after, 1)
                wz_error = float(wz - vel_after[2])
                if fell_at is None and z < FALL_Z:
                    fell_at = t
                    print(f"fell {title} at {t:.2f}s z={z:.2f}", flush=True)
                if step % render_every == 0:
                    camera.lookat[:] = data.xpos[pelvis]
                    renderer.update_scene(data, camera=camera)
                    frame = _overlay(renderer.render(), title, t, yaw_deg, z, wz_error)
                    encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
                if step % 25 == 0 or step == steps - 1:
                    rows.append(
                        {
                            "t": t,
                            "name": title,
                            "x": float(delta[0]),
                            "y": float(delta[1]),
                            "z": z,
                            "yaw_deg": yaw_deg,
                            "lat": lat,
                            "wz_cmd": float(wz),
                            "wz": float(vel_after[2]),
                            "wz_error": wz_error,
                            "fell_at": fell_at,
                        }
                    )
                    print(
                        f"t={t:.1f}s {title} z={z:.2f} yaw={yaw_deg:+.1f} wz_err={wz_error:+.2f}",
                        flush=True,
                    )
    finally:
        encoder.stdin.close()
        code = encoder.wait()
        renderer.close()
        if code != 0:
            raise RuntimeError(f"ffmpeg exited {code} for {out}")
    print(json.dumps({"name": title, "fell_at": fell_at, "last": rows[-1]}), flush=True)
    return rows


def main() -> None:
    global OUT_GENESIS, OUT_MUJOCO, LOG, BEARING_DEG, BEARING
    OUT_GENESIS = Path(sys.argv[1])
    OUT_MUJOCO = Path(sys.argv[2])
    LOG = Path(sys.argv[3])
    BEARING_DEG = float(sys.argv[4]) if len(sys.argv) > 4 else -99.0
    BEARING = math.radians(BEARING_DEG)
    for path in (OUT_GENESIS, OUT_MUJOCO, LOG):
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
    OUT_GENESIS.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.extend(_rollout(GENESIS_BASE, "Genesis-trained base", OUT_GENESIS))
    rows.extend(_rollout(MUJOCO_BASE, "MuJoCo-trained base", OUT_MUJOCO))
    LOG.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"Wrote {OUT_GENESIS}, {OUT_MUJOCO}, and {LOG}", flush=True)


if __name__ == "__main__":
    main()
