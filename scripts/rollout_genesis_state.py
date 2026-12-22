"""Roll the four-panel Genesis controller and save the full state of each step.

Rendering is skipped. The saved state is scored later by score_states.py.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "Genesis"))
_PROJECT_SITE = ROOT / ".venv" / "lib" / "python3.13" / "site-packages"
if _PROJECT_SITE.is_dir():
    sys.path.append(str(_PROJECT_SITE))

import genesis as gs  # noqa: E402
import record_genesis as rec  # noqa: E402
from slobot_humanoid.g1.config import DECIMATION  # noqa: E402
from slobot_humanoid.g1.env import G1Env  # noqa: E402


def _full_state(env: G1Env) -> np.ndarray:
    pos = rec._as_batch(env.robot.get_pos(), env.num_envs)
    quat = rec._as_batch(env.robot.get_quat(), env.num_envs)
    lin = rec._as_batch(env.robot.get_vel(), env.num_envs)
    ang = rec._as_batch(env.robot.get_ang(), env.num_envs)
    q = rec._as_batch(env.robot.get_dofs_position(env._motor_dof_idx), env.num_envs)
    dq = rec._as_batch(env.robot.get_dofs_velocity(env._motor_dof_idx), env.num_envs)
    return torch.cat((pos, quat, q, lin, ang, dq), dim=-1).detach().cpu().numpy()


def main() -> None:
    bearing = float(sys.argv[1])
    out = Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    rec.BEARING_DEG = bearing
    rec.BEARING = math.radians(bearing)

    actors, scales, offsets = [], [], []
    for spec in (rec.GENESIS_BASE, rec.MUJOCO_BASE):
        actor, scale, offset = rec._load_actor(spec)
        actors.append(actor)
        scales.append(scale)
        offsets.append(offset)

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")
    env = G1Env(num_envs=2, show_viewer=False, gain_scale=1.0, max_collision_pairs=8192)
    device = gs.device
    actors = [actor.to(device).eval() for actor in actors]
    scale = scales[0].to(device)
    offset = offsets[0].to(device)
    env.home_dof = offset
    env._reset_pose()
    for _ in range(DECIMATION):
        env.scene.step()

    origin = rec._as_batch(env.robot.get_pos(), 2)[:, :2].clone()
    steps = int(round(rec.SECONDS / (rec.SIM_DT * DECIMATION)))
    states = np.zeros((steps, 2, 71), dtype=np.float32)
    actions = np.zeros((steps, 2, 29), dtype=np.float32)
    commands = np.zeros((steps, 2, 3), dtype=np.float32)
    print(f"Genesis state rollout bearing {bearing}", flush=True)
    with torch.no_grad():
        for step in range(steps):
            pos = rec._as_batch(env.robot.get_pos(), 2)
            quat = rec._as_batch(env.robot.get_quat(), 2)
            yaw = rec._yaw(quat)
            rel = pos[:, :2] - origin
            lat = -rel[:, 0] * math.sin(rec.BEARING) + rel[:, 1] * math.cos(rec.BEARING)
            wz = (rec.HEADING_STIFFNESS * rec._wrap(rec.BEARING - yaw) + rec.CROSS_TRACK * (-lat)).clamp(-3.14, 3.14)
            command = torch.stack(
                (pos.new_full((2,), rec.SPEED), torch.zeros_like(wz), wz),
                dim=-1,
            )
            obs = rec._rep_state(env)
            raw = torch.stack(
                [actors[i](obs[i].view(1, 1, rec.OBS_DIM), command[i].view(1, 3)).view(-1) for i in range(2)]
            )
            target = raw * scale + offset
            env.robot.control_dofs_position(target, env._motor_dof_idx)
            for _ in range(DECIMATION):
                env.scene.step()
            states[step] = _full_state(env)
            actions[step] = raw.detach().cpu().numpy()
            commands[step] = command.detach().cpu().numpy()
            if step % 250 == 0 or step == steps - 1:
                t = (step + 1) * rec.SIM_DT * DECIMATION
                z = rec._as_batch(env.robot.get_pos(), 2)[:, 2]
                print(f"t={t:.1f}s z={float(z[0]):.2f},{float(z[1]):.2f}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        states=states,
        actions=actions,
        commands=commands,
        names=np.array(["Genesis-trained", "MuJoCo-trained"]),
        bearing_deg=np.array(bearing),
        seconds=np.array(rec.SECONDS),
    )
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
