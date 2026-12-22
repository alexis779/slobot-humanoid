"""Velocity actor used by the four-panel recordings."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

OBS_DIM = 68
GOAL_DIM = 3
LATENT_DIM = 32
ACTION_DIM = 29
HIDDEN = (2048, 1024, 512, 256)
NORM_EPS = 1e-2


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


def load_actor(checkpoint: Path | str):
    from slobot_humanoid.hub import model_dir

    checkpoint = model_dir(checkpoint)
    actor = WalkActor()
    actor.load_state_dict(torch.load(checkpoint / "actor.pt", map_location="cpu", weights_only=False))
    actor.eval()
    world_model = torch.load(checkpoint / "world_model.pt", map_location="cpu", weights_only=False)
    scale = world_model["dynamics"]["action_scale"].flatten().float()
    offset = world_model["dynamics"]["action_offset"].flatten().float()
    return actor, scale, offset
