"""Record Genesis-trained and MuJoCo-trained bases in Genesis. CROSS_TRACK defaults to 0.3."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "Genesis"))
_PROJECT_SITE = ROOT / ".venv" / "lib" / "python3.13" / "site-packages"
if _PROJECT_SITE.is_dir():
    sys.path.append(str(_PROJECT_SITE))

import genesis as gs  # noqa: E402
from genesis.options.vis import DirectionalLight  # noqa: E402
from slobot_humanoid.actor import OBS_DIM, load_actor as _load_actor  # noqa: E402
from slobot_humanoid.g1.config import DECIMATION, SIM_DT  # noqa: E402
from slobot_humanoid.g1.env import G1Env  # noqa: E402
from slobot_humanoid.overlay import overlay  # noqa: E402

from slobot_humanoid.hub import GENESIS_MODEL, MUJOCO_MODEL  # noqa: E402

GENESIS_BASE = __import__("os").environ.get("GENESIS_BASE", GENESIS_MODEL)
MUJOCO_BASE = __import__("os").environ.get("MUJOCO_BASE", MUJOCO_MODEL)
SPEED = 0.6
HEADING_STIFFNESS = 0.5
CROSS_TRACK = float(__import__("os").environ.get("CROSS_TRACK", "0.3"))
FALL_Z = 0.40
BEARING_DEG = -99.0
BEARING = math.radians(BEARING_DEG)
SECONDS = 20.0
FPS = 25
PANEL = (640, 360)
OUT_GENESIS = Path("genesis-sim-genesis-trained.mp4")
OUT_MUJOCO = Path("genesis-sim-mujoco-trained.mp4")
LOG = Path("genesis.jsonl")
TITLES = ("Genesis-trained base", "MuJoCo-trained base")
SIM_NAME = "Genesis sim"


def _quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    w = quat[..., :1]
    xyz = quat[..., 1:]
    a = vec * (2.0 * w * w - 1.0)
    b = torch.cross(xyz, vec, dim=-1) * w * 2.0
    c = xyz * (xyz * vec).sum(dim=-1, keepdim=True) * 2.0
    return a + b + c


def _quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    xyz = -quat[..., 1:]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec + quat[..., :1] * t + torch.cross(xyz, t, dim=-1)


def _yaw(quat: torch.Tensor) -> torch.Tensor:
    forward = quat.new_zeros(quat.shape[0], 3)
    forward[:, 0] = 1.0
    pointed = _quat_apply(quat, forward)
    return torch.atan2(pointed[:, 1], pointed[:, 0])


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _as_batch(value: torch.Tensor, n_envs: int) -> torch.Tensor:
    if value.ndim == 1:
        return value.unsqueeze(0).expand(n_envs, -1)
    return value


def _rep_state(env: G1Env) -> torch.Tensor:
    n_envs = env.num_envs
    pos = _as_batch(env.robot.get_pos(), n_envs)
    quat = _as_batch(env.robot.get_quat(), n_envs)
    lin_vel = _as_batch(env.robot.get_vel(), n_envs)
    ang_vel = _as_batch(env.robot.get_ang(), n_envs)
    q = _as_batch(env.robot.get_dofs_position(env._motor_dof_idx), n_envs)
    dq = _as_batch(env.robot.get_dofs_velocity(env._motor_dof_idx), n_envs)
    down = pos.new_zeros(n_envs, 3)
    down[:, 2] = -1.0
    return torch.cat(
        (
            pos[:, 2:3],
            _quat_apply_inverse(quat, down),
            _quat_apply_inverse(quat, lin_vel),
            _quat_apply_inverse(quat, ang_vel),
            q,
            dq,
        ),
        dim=-1,
    )


def _rgb(camera) -> np.ndarray:
    image = camera.render(rgb=True)[0]
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 4:
        image = image[0]
    if image.dtype != np.uint8:
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return image


def _overlay(image: np.ndarray, mode: str, t: float, heading_deg: float, z: float, wz_error: float) -> np.ndarray:
    return overlay(image, SIM_NAME, mode, t, heading_deg, z, wz_error, BEARING_DEG, CROSS_TRACK != 0.0)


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
    actors = []
    scales = []
    offsets = []
    for spec in (GENESIS_BASE, MUJOCO_BASE):
        actor, scale, offset = _load_actor(spec)
        actors.append(actor)
        scales.append(scale)
        offsets.append(offset)
    if float((offsets[0] - offsets[1]).abs().max()) > 1e-5 or float((scales[0] - scales[1]).abs().max()) > 1e-5:
        raise SystemExit("the two checkpoints do not share action scale and default pose")

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")
    camera = dict(res=PANEL, pos=(2.0, -2.4, 1.5), lookat=(0.0, 0.0, 0.8), fov=42, far=20.0, GUI=False)
    env = G1Env(
        num_envs=2,
        show_viewer=False,
        gain_scale=1.0,
        max_collision_pairs=8192,
        vis_options=gs.options.VisOptions(
            split_envs=True,
            rendered_envs_idx=(0, 1),
            lights=[DirectionalLight(dir=(-0.5, 0.6, -1.2), color=(1.0, 1.0, 1.0), intensity=4.0)],
        ),
        cameras=tuple({**camera, "env_idx": index} for index in range(2)),
    )
    device = gs.device
    actors = [actor.to(device).eval() for actor in actors]
    scale = scales[0].to(device)
    offset = offsets[0].to(device)
    env.home_dof = offset
    env._reset_pose()
    for cam in env.cameras:
        cam.follow_entity(env.robot)

    origin = _as_batch(env.robot.get_pos(), 2)[:, :2].clone()
    control_dt = SIM_DT * DECIMATION
    max_steps = max(1, round(SECONDS / control_dt))
    render_every = max(1, round(1.0 / (FPS * control_dt)))
    log_every = max(1, round(1.0 / control_dt))
    OUT_GENESIS.parent.mkdir(parents=True, exist_ok=True)
    encoders = (_encoder(OUT_GENESIS), _encoder(OUT_MUJOCO))
    samples: list[dict] = []
    fell_at = [None, None]
    print(f"Recording both bases in Genesis at {BEARING_DEG:.0f} deg for {SECONDS:.0f}s", flush=True)
    try:
        for step in range(max_steps):
            pos = _as_batch(env.robot.get_pos(), 2)
            quat = _as_batch(env.robot.get_quat(), 2)
            yaw = _yaw(quat)
            delta = pos[:, :2] - origin
            lat = -delta[:, 0] * math.sin(BEARING) + delta[:, 1] * math.cos(BEARING)
            wz = (HEADING_STIFFNESS * _wrap(pos.new_tensor(BEARING) - yaw) + CROSS_TRACK * (-lat)).clamp(-3.14, 3.14)
            command = torch.stack((pos.new_full((2,), SPEED), torch.zeros_like(wz), wz), dim=-1)
            state = _rep_state(env).view(2, 1, OBS_DIM)
            with torch.no_grad():
                raw = torch.cat(
                    [actors[i](state[i : i + 1], command[i : i + 1]) for i in range(2)],
                    dim=0,
                )
            env.robot.control_dofs_position(raw * scale + offset, env._motor_dof_idx)
            for _ in range(DECIMATION):
                env.scene.step()

            pos = _as_batch(env.robot.get_pos(), 2)
            quat = _as_batch(env.robot.get_quat(), 2)
            yaw = _yaw(quat)
            rel = pos[:, :2] - origin
            drift = -rel[:, 0] * math.sin(BEARING) + rel[:, 1] * math.cos(BEARING)
            ang_vel = _as_batch(env.robot.get_ang(), 2)
            body_wz = _quat_apply_inverse(quat, ang_vel)[:, 2]
            wz_error = wz - body_wz
            t = (step + 1) * control_dt
            for i in range(2):
                if fell_at[i] is None and float(pos[i, 2]) < FALL_Z:
                    fell_at[i] = t
                    print(f"fell {TITLES[i]} at {t:.2f}s z={float(pos[i, 2]):.2f}", flush=True)
            if step % render_every == 0:
                for i, encoder in enumerate(encoders):
                    frame = _overlay(
                        _rgb(env.cameras[i]),
                        TITLES[i],
                        t,
                        math.degrees(float(yaw[i])),
                        float(pos[i, 2]),
                        float(wz_error[i]),
                    )
                    encoder.stdin.write(frame.tobytes())
            if step % log_every == 0 or step == max_steps - 1:
                samples.append(
                    {
                        "t": t,
                        "modes": [
                            {
                                "name": TITLES[i],
                                "x": float(pos[i, 0] - origin[i, 0]),
                                "y": float(pos[i, 1] - origin[i, 1]),
                                "z": float(pos[i, 2]),
                                "yaw_deg": math.degrees(float(yaw[i])),
                                "lat": float(drift[i]),
                                "wz_cmd": float(wz[i]),
                                "wz": float(body_wz[i]),
                                "wz_error": float(wz_error[i]),
                            }
                            for i in range(2)
                        ],
                    }
                )
            if step % max(1, round(0.5 / control_dt)) == 0 or step == max_steps - 1:
                print(
                    f"t={t:.2f}s "
                    + " ".join(
                        f"{TITLES[i]} (z={float(pos[i, 2]):.2f},yaw={math.degrees(float(yaw[i])):.0f},wz_err={float(wz_error[i]):+.2f})"
                        for i in range(2)
                    ),
                    flush=True,
                )
    finally:
        codes = []
        for encoder in encoders:
            encoder.stdin.close()
            codes.append(encoder.wait())
        LOG.write_text("".join(json.dumps(sample) + "\n" for sample in samples))
        if any(code != 0 for code in codes):
            raise RuntimeError(f"ffmpeg exited {codes}")
    print(json.dumps({"samples": len(samples), "fell_at": fell_at, "last": samples[-1]}), flush=True)
    print(f"Wrote {OUT_GENESIS}, {OUT_MUJOCO}, and {LOG}", flush=True)


if __name__ == "__main__":
    main()
