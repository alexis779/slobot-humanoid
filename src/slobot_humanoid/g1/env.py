"""Load the Unitree G1 and hold mjlab's knees-bent pose."""

from __future__ import annotations

import torch

import genesis as gs

from .config import (
    ANCHOR_BODY_NAME,
    HOLD_GAIN_SCALE,
    ROOT_POS,
    ROOT_QUAT,
    SIM_DT,
    actuator_for,
    g1_xml,
    home_joint_position,
)


class G1Env:
    """One or more G1s on a plane, position-controlled with the mjlab servo gains."""

    def __init__(
        self,
        num_envs: int = 1,
        show_viewer: bool = False,
        gain_scale: float = HOLD_GAIN_SCALE,
        vis_options=None,
        cameras: tuple[dict, ...] = (),
        max_collision_pairs: int = 1024,
    ):
        xml = g1_xml()
        if not xml.is_file():
            raise FileNotFoundError(f"G1 MJCF not found: {xml}")

        self.num_envs = num_envs
        self.gain_scale = gain_scale
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=SIM_DT,
                substeps=1,
            ),
            rigid_options=gs.options.RigidOptions(
                # mjlab's G1 enables collisions between the capsule geoms, feet included.
                enable_self_collision=True,
                max_collision_pairs=max_collision_pairs,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.8, -1.6, 1.4),
                camera_lookat=(0.0, 0.0, 0.8),
                camera_fov=55,
            ),
            vis_options=vis_options,
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(
                file=str(xml),
            ),
        )
        # Cameras have to exist before build. Each spec is forwarded to Scene.add_camera.
        self.cameras = [self.scene.add_camera(**spec) for spec in cameras]
        self.scene.build(n_envs=num_envs)

        self.anchor = self.robot.get_link(ANCHOR_BODY_NAME)
        self._motor_dof_idx: list[int] = []
        self._motor_q_idx: list[int] = []
        self._home_dof = []
        kp, kv, armature, effort, vel_limit = [], [], [], [], []
        for joint in self.robot.joints:
            if joint.n_dofs != 1:
                continue
            actuator = actuator_for(joint.name)
            self._motor_dof_idx.append(joint.dofs_idx_local[0])
            self._motor_q_idx.append(joint.qs_idx_local[0])
            position = home_joint_position(joint.name)
            self._home_dof.append(position)
            kp.append(actuator.stiffness)
            kv.append(actuator.damping)
            armature.append(actuator.armature)
            effort.append(actuator.effort_limit)
            vel_limit.append(actuator.velocity_limit)

        if len(self._motor_dof_idx) != 29:
            raise RuntimeError(f"expected 29 actuated joints, found {len(self._motor_dof_idx)}")

        dofs = self._motor_dof_idx
        self.robot.set_dofs_kp([value * gain_scale for value in kp], dofs)
        self.robot.set_dofs_kv([value * gain_scale for value in kv], dofs)
        self.robot.set_dofs_armature(armature, dofs)
        self.robot.set_dofs_force_range([-e for e in effort], effort, dofs)
        self.robot.set_dofs_vel_limit(vel_limit, dofs)

        self.home_dof = torch.tensor(self._home_dof, dtype=gs.tc_float, device=gs.device)
        self._reset_pose()

    def _reset_pose(self) -> None:
        qpos = torch.zeros((self.robot.n_qs,), dtype=gs.tc_float, device=gs.device)
        root = next(joint for joint in self.robot.joints if joint.name == "floating_base_joint")
        qpos[root.qs_idx_local[0:3]] = torch.tensor(ROOT_POS, dtype=gs.tc_float, device=gs.device)
        qpos[root.qs_idx_local[3:7]] = torch.tensor(ROOT_QUAT, dtype=gs.tc_float, device=gs.device)
        qpos[self._motor_q_idx] = self.home_dof
        self.robot.set_qpos(qpos, zero_velocity=True)
        self.robot.control_dofs_position(self.home_dof, self._motor_dof_idx)

    def step(self):
        self.robot.control_dofs_position(self.home_dof, self._motor_dof_idx)
        self.scene.step()

    def pelvis_height(self) -> float:
        pos = self.robot.get_pos()
        if pos.ndim == 2:
            pos = pos[0]
        return float(pos[2])
