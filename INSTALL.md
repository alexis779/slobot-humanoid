# Setup, training, and scoring

This note has the install, checkpoint, training, recording, and reward-scoring commands. The problem statement, the SuperMimic framework, and the walk analysis are in [README.md](README.md).

## Install

SuperMimic is a git dependency in `pyproject.toml`, from [alexis779/supermimic](https://github.com/alexis779/supermimic). The G1 walk trainer is [pull request 1](https://github.com/alexis779/supermimic/pull/1), merged into `main`. mjlab and MuJoCo Menagerie are the published packages. `uv sync` installs them. Genesis is imported from the sibling checkout `../Genesis`, and Genesis runs use that checkout's virtual environment. The G1 file is the Menagerie entry point `g1_mjlab`. The reward reads the `bones_walk` Hugging Face dataset.

```bash
cd slobot-humanoid
uv sync
uv run python scripts/download_checkpoints.py
```

`scripts/download_checkpoints.py` prefetches the two Hugging Face models and the published `bones_walk` dataset into the Hugging Face cache. Scoring uses the local yaw-aligned pack `../supermimic/data/bones_walk`, or `MOTION` if that variable is set.

## Checkpoints

The walks use these two Hugging Face models:

| Policy | Hub model |
| --- | --- |
| Genesis-trained base | `alexis779/supermimic-g1-velocity-bones-walk-genesis` |
| MuJoCo-trained base | `alexis779/supermimic-g1-velocity-bones-walk-mujoco` |

The Genesis model is the iteration-5000 checkpoint. The MuJoCo actor is `99c3e293672575f5231b49206ef36585a2b678466cc3f901f84c7a7ae4b54ec7`.

The walk motions are the Hugging Face dataset `alexis779/supermimic-motions-bones-walk`. Clips whose mean pelvis yaw was near −90° were rotated by 180° so headings sit near +90°. Scoring uses the local pack `../supermimic/data/bones_walk` when that directory is present.

```bash
uv run python scripts/download_checkpoints.py
export GENESIS_BASE="alexis779/supermimic-g1-velocity-bones-walk-genesis"
export MUJOCO_BASE="alexis779/supermimic-g1-velocity-bones-walk-mujoco"
export MOTION="$(uv run python -c 'from slobot_humanoid.hub import MOTION_DATASET; print(MOTION_DATASET)')"
```

Each model contains `actor.pt` and `world_model.pt`. The actor reads the 68-number generalized-coordinate state and the velocity goal. The joint target is `action * scale + offset`, with scale and offset stored on the world model.

## Train

The trainers are the installed SuperMimic package. The walk pack is the local yaw-aligned directory above. SuperMimic reads a directory, so the commands below use that pack.

```bash
export MOTION="$(uv run python -c 'from slobot_humanoid.hub import MOTION_DATASET, dataset_dir; print(dataset_dir(MOTION_DATASET))')"
```

MuJoCo base:

```bash
uv run python -m supermimic.scripts.train \
  SuperMimic-GenCoord-G1 \
  --motion-file "$MOTION" \
  --num-envs 1024
```

The Hugging Face job that produced the MuJoCo walk trains the velocity slot on `bones_walk` for 5000 iterations with 1024 environments. The checkpoint used by the walks is that retrain, published at `alexis779/supermimic-g1-velocity-bones-walk-mujoco`.

Genesis base:

```bash
export PYTHONPATH="$PWD/../Genesis:$PWD/src:$PWD/.venv/lib/python3.13/site-packages"
export LD_LIBRARY_PATH="$PWD/../Genesis/.venv/lib/python3.12/site-packages/_rocm_sdk_core/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCM_PATH="$PWD/../Genesis/.venv/lib/python3.12/site-packages/_rocm_sdk_core/lib"
../Genesis/.venv/bin/python -m supermimic.scripts.train_genesis \
  --motion "$MOTION" \
  --num-envs 1024 \
  --max-iterations 5000
```

The walks use the Genesis checkpoint saved at iteration 5000.

A short local Genesis smoke run:

```bash
../Genesis/.venv/bin/python -m supermimic.scripts.train_genesis \
  --motion "$MOTION" \
  --num-envs 4 \
  --max-iterations 40 \
  --max-minutes 12
```

## Record the videos

```bash
cd slobot-humanoid
scripts/reproduce.sh 0 artifacts/bearing-0
scripts/reproduce.sh -99 artifacts/bearing-m99
```

Each command records the Genesis row, records the MuJoCo row, stacks the four panels, and writes the pelvis trajectories. The commanded bearing is a dotted line on that trajectory chart. Set `CROSS_TRACK=0` to record the same walks with cross-track correction off.

The MuJoCo recorder uses the same position actuators as training: it writes the joint target to `ctrl`, and MuJoCo applies the PD. Encoder bias stays at zero. That is the loop used by the videos. Each recording is 20 s.

## Score the reward

The video logs store pelvis pose, not the full state. A fresh rollout of the same controller is scored with the tracking reward on the real post-step state. The clip reference stays on frame 27596. A perfect step scores 0.24 before the action-rate and joint-limit penalties. The positive terms sum to 12, and the control period is 0.02 s.

MuJoCo simulator, both bearings:

```bash
uv run python scripts/score_mujoco_reward.py 0 artifacts/reward-mujoco-0-wz-err-20s.json
uv run python scripts/score_mujoco_reward.py -99 artifacts/reward-mujoco-m99-wz-err-20s.json
```

The motion reference is frame 27596 of the `bones_walk` dataset.

Genesis simulator:

```bash
export LD_LIBRARY_PATH="$PWD/../Genesis/.venv/lib/python3.12/site-packages/_rocm_sdk_core/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCM_PATH="$PWD/../Genesis/.venv/lib/python3.12/site-packages/_rocm_sdk_core/lib"
../Genesis/.venv/bin/python scripts/rollout_genesis_state.py 0 artifacts/genesis-state-0-wz-err-20s.npz
../Genesis/.venv/bin/python scripts/rollout_genesis_state.py -99 artifacts/genesis-state-m99-wz-err-20s.npz
uv run python scripts/score_states.py artifacts/genesis-state-0-wz-err-20s.npz artifacts/reward-genesis-0-wz-err-20s.json
uv run python scripts/score_states.py artifacts/genesis-state-m99-wz-err-20s.npz artifacts/reward-genesis-m99-wz-err-20s.json
```

```bash
uv run python scripts/plot_reward.py figures/reward-0-wz-err-20s.png \
  artifacts/reward-genesis-0-wz-err-20s.json artifacts/reward-mujoco-0-wz-err-20s.json
uv run python scripts/plot_reward.py figures/reward-m99-wz-err-20s.png \
  artifacts/reward-genesis-m99-wz-err-20s.json artifacts/reward-mujoco-m99-wz-err-20s.json
```

The published reward charts use the cross-track-on controller.
