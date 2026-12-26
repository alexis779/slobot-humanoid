# Teaching a humanoid to walk

This note states the walking problem, the SuperMimic reinforcement-learning framework that trained the policies, the walk dataset those policies were trained on, and the 20 s results. Install, training, and scoring commands are in [INSTALL.md](INSTALL.md).

## Summary

Each video is a 20 s four-panel walk with cross-track on. The top row is Genesis. The bottom row is MuJoCo. The left column is the Genesis-trained base. The right column is the MuJoCo-trained base.

### Bearing 0 deg

The Genesis-trained base holds the commanded heading. The MuJoCo-trained base drifts off the bearing.

https://github.com/user-attachments/assets/6a7c1dc9-031a-43ce-aec4-69203a5e15e6

### Bearing −99 deg

The Genesis-trained base turns onto the commanded bearing. The MuJoCo-trained base ends to the right of that bearing and covers less distance along it.

https://github.com/user-attachments/assets/a3e6ce06-f4d2-4717-ba36-8ce6827803aa

## Open question

The MuJoCo-trained base keeps a stepping gait. The yaw command stays ahead of the body yaw rate, and the robot stays on that stepping motion in both Genesis and MuJoCo. The Genesis-trained base reduces the yaw-rate error and turns.

Why does the MuJoCo-trained policy step instead of turning to match the yaw command?

## The problem

A Unitree G1 should walk at 0.6 m/s along a commanded bearing and stay upright. Two SuperMimic velocity policies are compared:

- The Genesis-trained base was trained on transitions collected in Genesis.
- The MuJoCo-trained base was trained on transitions collected in MuJoCo.

Each policy is rolled out for 20 s in both simulators, at bearing 0 deg and at a drawn bearing of −99 deg.

### Cross-track

The deploy command is body-frame `[vx, vy, wz]`, with `vx = 0.6` and `vy = 0`. The yaw rate always includes the heading error. Cross-track error is added only when that correction is on.

`Δx` and `Δy` are the pelvis position minus the start position. `ψ` is the commanded heading. `wrap` folds an angle into `[−π, π]`:

```text
heading_error = wrap(commanded_heading - actual_heading)
cross_track_error = -(-Δx * sin(ψ) + Δy * cos(ψ))
wz = clip(0.5 * heading_error + k * cross_track_error, -3.14, 3.14)
```

`k` is 0 with cross-track off and 0.3 with cross-track on. The question is how closely each policy follows the bearing, and how much of that tracking comes from the extra cross-track term.

The figures below use one example pose: commanded heading 0 deg, actual heading 25 deg, and the robot 1.2 m to the left of the path. That pose gives heading error −0.44 rad, cross-track error −1.2 m, and `wz` −0.58 rad/s with cross-track on.

![Heading and cross-track](figures/cross-track-heading.png)

![Yaw-rate feedback loop](figures/cross-track-feedback-loop.png)

## SuperMimic

[SuperMimic](https://supermimic.github.io) trains a humanoid whole-body controller with one differentiable world model. The paper is [SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://arxiv.org/abs/2610.28480), Liao et al., CoRL 2026. Training alternates three steps in one loop. The current policy collects simulator transitions. The world model is fit to short windows of those transitions. The policy and critic are then improved by backpropagation through imagined rollouts of the frozen world model.

![SuperMimic components](figures/supermimic-components.png)

The policies in this repository use the velocity goal interface. The actor reads a 68-number generalized-coordinate state and the command `[vx, vy, wz]`. The joint target is `action * scale + offset`, with scale and offset stored on the world model.

### Actor-Critic

The actor is the deterministic policy `a = π(o, g)`. The observation `o` is the robot state the controller can see. The goal `g` is the velocity command. The critic `V` estimates the return. Imagined rollouts are short. The paper uses a 32-step horizon. The critic bootstraps the return beyond that horizon, so the world model only has to stay accurate inside the window. The critic is fit to generalized-advantage-estimation returns on those imagined transitions. At deploy time only the actor is used.

### World Model

The simulator need not provide gradients. SuperMimic learns a differentiable surrogate of the shared rigid-body dynamics. The world model predicts the next state, the reward, the observation, and the termination. It is fit on short autoregressive windows of logged transitions, then held fixed while the actor and critic are updated. Because the model is differentiable, the policy gradient is the gradient of the imagined return with respect to the actions. The checkpoint file `world_model.pt` stores that dynamics model together with the action scale and the default pose.

### State

The full simulator state of the G1 has 71 numbers:

```text
[root_pos(3), root_quat(4), q(29), root_lin_vel(3), root_ang_vel(3), dq(29)]
```

The actor observation used here is the 68-number generalized-coordinate representation of that state: pelvis height, projected gravity, body-frame linear and angular velocity, the 29 joint positions, and the 29 joint velocities. The control period is 0.02 s. The root quaternion is stored as `wxyz`.

### Action

The action is a 29-dimensional joint command. It maps to a position setpoint about the default pose. Low PD gains make that setpoint a proxy for joint torque. The same action layout is used in Genesis and in MuJoCo.

### Reward

The paper trains motion tracking with the BeyondMimic tracking reward, without the self-collision penalty, and trains the velocity interface with a velocity-tracking reward. Every term is multiplied by the 0.02 s control period.

The walks in this repository are scored with the SuperMimic tracking reward on the real post-step state. That reward keeps the body and root tracking terms, adds command linear velocity, command yaw rate, and heading, and adds posture terms for waist roll, hip roll and yaw, and torso upright. The positive weights sum to 12. Action-rate and joint-limit penalties are subtracted after that sum. A perfect step therefore scores 0.24. The motion reference stays on frame 27596 of the `bones_walk` dataset.

## Control loop

Each walk step lasts 0.02 s. The environment holds the current state and sends the observation to the policy. The goal arrives as a separate input. The policy returns an action. The environment applies that action, steps, and returns the next observation and reward.

![Generic control loop](figures/rl-control-loop.jpg)

On the G1 walk, the simulator is the environment, the actor is the policy, the observation is the 68-number state, the goal is the velocity command, and the action is the 29-number joint command. The simulator turns the action into a PD joint target and runs 4 sim steps of 0.005 s.

The actor is goal-conditioned:

`a = π(o, g)`

- `o` is the 68-number robot observation from the simulator
- `g` is the velocity command `[vx, vy, wz]`, the goal for the humanoid

![G1 control loop](figures/control-loop.jpg)

## Dataset

The policies were trained on walk clips. A person walked while sensors recorded the motion. That recording is motion-capture (MoCap) data. The MoCap was then retargeted onto the Unitree G1 geometry, so each frame is a G1 pose. From that retargeted library, only walk clips were selected.

The source library is [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed). Bones Studio captured the walks with Vicon optical motion capture at 120 fps. NVIDIA retargeted those takes to Unitree G1 joint trajectories. The walk pack used here keeps 771 clips, resampled to 50 fps, and is published as [`alexis779/supermimic-motions-bones-walk`](https://huggingface.co/datasets/alexis779/supermimic-motions-bones-walk). Clips whose mean pelvis yaw was near −90° are rotated by 180° so headings sit near +90°. Together the clips last about 81 minutes.

The chart below is the pelvis yaw probability over every frame, in 10° bins. After the rotation, 99.2% of frames lie within 15° of +90°.

![Pelvis yaw probability](figures/dataset-yaw-probability.png)

One clip from that pack is `walk_ff_start_180_R_002__A234`. It starts from a stand, walks, and turns. The kinematic replay and the joint time series of that clip are in [CLIP.md](CLIP.md).

## Analysis

Each trajectory chart draws the commanded bearing as a dotted line. Every panel stayed up for the full 20 s. Cross-track off is shown first, then cross-track on.

### Cross-track off

With `k = 0`, the yaw command follows heading error alone. The Genesis-trained base stays closer to the dotted bearing than the MuJoCo-trained base. Both policies leave the bearing farther than they do with cross-track on.

#### Bearing 0 deg

The Genesis-trained base finished near yaw 8 deg in Genesis and 6 deg in MuJoCo, at about y = 1.4 m and y = 0.7 m. The MuJoCo-trained base drifted to the left of the bearing and finished near yaw 35 deg in Genesis and 42 deg in MuJoCo, at about y = 4.7 m and y = 4.6 m.

![Pelvis trajectories at 0 deg, cross-track off](figures/trajectories-0-cross-track-off-bearing-20s.png)

#### Bearing −99 deg

The Genesis-trained base finished near yaw −84 deg in Genesis and −86 deg in MuJoCo, short of the commanded bearing, and ended several metres to the right of the dotted line. The MuJoCo-trained base finished near yaw −55 deg in both simulators and ended farther to the right.

![Pelvis trajectories at -99 deg, cross-track off](figures/trajectories-m99-cross-track-off-bearing-20s.png)

### Cross-track on

With `k = 0.3`, the yaw command also pulls the robot back toward the bearing. Both policies stay nearer the dotted line than they do with cross-track off. The Genesis-trained base still tracks the bearing more closely, and it earns the higher cumulative reward in both simulators.

The published four-panel videos use this controller. They are in the Summary section above.

Yaw-rate error is the commanded yaw rate minus the body yaw rate. Each error line is a 2 s trailing average. The command yaw-rate reward is `0.02 * 1.5 * exp(-error^2 / 0.4^2)`. A perfect step adds 0.03, so 20 s of perfect yaw tracking scores 30.

#### Bearing 0 deg

The Genesis-trained base finished near yaw −2 deg in Genesis and −6 deg in MuJoCo, with lateral error under 0.3 m. The MuJoCo-trained base drifted and finished near yaw −18 deg in Genesis and −12 deg in MuJoCo. Cumulative tracking reward over 20 s: Genesis sim 138.0 for the Genesis-trained base and 124.3 for the MuJoCo-trained base; MuJoCo sim 138.0 and 124.9.

![Pelvis trajectories at 0 deg, cross-track on](figures/trajectories-0-cross-track-on-bearing-20s.png)

![Cumulative reward at 0 deg](figures/reward-0-wz-err-20s.png)

The Genesis-trained yaw-rate error stays near −0.1 rad/s. The MuJoCo-trained error grows to about −0.3 to −0.4 rad/s while the robot drifts off the bearing. Cumulative command yaw-rate reward over 20 s: Genesis sim 27.9 for the Genesis-trained base and 16.8 for the MuJoCo-trained base; MuJoCo sim 28.0 and 17.3.

![Yaw-rate error at 0 deg](figures/yaw-rate-error-0-wz-err-20s.png)

![Cumulative yaw reward at 0 deg](figures/yaw-reward-0-wz-err-20s.png)

#### Bearing −99 deg

The Genesis-trained base finished near yaw −94 deg in Genesis and −99 deg in MuJoCo. The MuJoCo-trained base finished near yaw −102 deg in Genesis and −106 deg in MuJoCo, and it covered less distance along the bearing. Cumulative tracking reward over 20 s: Genesis sim 133.8 for the Genesis-trained base and 121.4 for the MuJoCo-trained base; MuJoCo sim 133.2 and 117.7.

![Pelvis trajectories at -99 deg, cross-track on](figures/trajectories-m99-cross-track-on-bearing-20s.png)

![Cumulative reward at -99 deg](figures/reward-m99-wz-err-20s.png)

The Genesis-trained yaw-rate error starts near −0.28 rad/s during the turn and moves toward −0.1 rad/s after the heading settles. The MuJoCo-trained error stays near −0.2 to −0.4 rad/s for the whole walk. Cumulative command yaw-rate reward over 20 s: Genesis sim 25.4 for the Genesis-trained base and 16.6 for the MuJoCo-trained base; MuJoCo sim 24.9 and 12.5.

![Yaw-rate error at -99 deg](figures/yaw-rate-error-m99-wz-err-20s.png)

![Cumulative yaw reward at -99 deg](figures/yaw-reward-m99-wz-err-20s.png)

The MuJoCo-trained base does not catch up the yaw command error. The yaw command stays ahead of the body yaw rate, and the policy stays on a stepping motion. The Genesis-trained base reduces that error and turns.
