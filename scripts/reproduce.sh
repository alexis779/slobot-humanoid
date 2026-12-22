#!/usr/bin/env bash
# Reproduce one four-panel video.
# Usage: scripts/reproduce.sh <bearing-deg> <out-dir>
# Layout: top Genesis sim, bottom MuJoCo sim; left Genesis-trained, right MuJoCo-trained.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BEARING="${1:?bearing in degrees}"
OUT="${2:?output directory}"
mkdir -p "$OUT"
export GENESIS_BASE="${GENESIS_BASE:-alexis779/supermimic-g1-velocity-bones-walk-genesis}"
export MUJOCO_BASE="${MUJOCO_BASE:-alexis779/supermimic-g1-velocity-bones-walk-mujoco}"
PY="${PY:-$ROOT/.venv/bin/python}"
GENESIS_PY="${GENESIS_PY:-$ROOT/../Genesis/.venv/bin/python}"
GENESIS_ROCM="${GENESIS_ROCM:-$ROOT/../Genesis/.venv/lib/python3.12/site-packages/_rocm_sdk_core/lib}"

export TORCHDYNAMO_DISABLE=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$GENESIS_ROCM${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCM_PATH="$GENESIS_ROCM"

"$GENESIS_PY" "$ROOT/scripts/record_genesis.py" \
  "$OUT/genesis-sim-genesis-trained.mp4" \
  "$OUT/genesis-sim-mujoco-trained.mp4" \
  "$OUT/genesis.jsonl" \
  "$BEARING"
"$PY" "$ROOT/scripts/record_mujoco.py" \
  "$OUT/mujoco-sim-genesis-trained.mp4" \
  "$OUT/mujoco-sim-mujoco-trained.mp4" \
  "$OUT/mujoco.jsonl" \
  "$BEARING"
"$PY" "$ROOT/scripts/stitch_four_panel.py" \
  "$OUT/genesis-sim-genesis-trained.mp4" \
  "$OUT/genesis-sim-mujoco-trained.mp4" \
  "$OUT/mujoco-sim-genesis-trained.mp4" \
  "$OUT/mujoco-sim-mujoco-trained.mp4" \
  "$OUT/four-panel-${BEARING}-wz-err-20s.mp4"
CROSS_TRACK_LABEL=on
if "$PY" -c 'import os, sys; sys.exit(0 if float(os.environ.get("CROSS_TRACK", "0.3")) == 0.0 else 1)'; then
  CROSS_TRACK_LABEL=off
fi
"$PY" "$ROOT/scripts/plot_trajectories.py" \
  "$BEARING" "$OUT/genesis.jsonl" "$OUT/mujoco.jsonl" "$OUT/trajectories-${BEARING}.png" "$CROSS_TRACK_LABEL"
