"""Classifier back-ends: frame embeddings (B, frames, dim) -> logits (B, 2).

To plug in a stronger back-end such as AASIST, write a module with that contract
whose constructor takes ``input_dim`` first, and register it:

    @register_backend("aasist")
    class AASISTBackend(nn.Module):
        def __init__(self, input_dim, **options): ...

Then set ``model.backend.type: aasist`` in the config. Nothing else changes.
"""

from __future__ import annotations

import torch
from torch import nn

BACKENDS: dict[str, type[nn.Module]] = {}


def register_backend(name: str):
    def decorator(cls):
        BACKENDS[name] = cls
        return cls
    return decorator


@register_backend("mlp")
class MLPBackend(nn.Module):
    """Mean+std pooling over time, then an MLP. ``hidden: []`` gives a linear head."""

    def __init__(self, input_dim: int, hidden: list[int] = (256,), dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(2 * input_dim)]
        width = 2 * input_dim
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        mean = frames.mean(dim=1)
        std = torch.sqrt(frames.var(dim=1, correction=0) + 1e-6)
        return self.net(torch.cat([mean, std], dim=-1))


def build_backend(cfg: dict, input_dim: int) -> nn.Module:
    options = dict(cfg)
    kind = options.pop("type")
    if kind not in BACKENDS:
        raise KeyError(f"Unknown backend {kind!r}; available: {sorted(BACKENDS)}")
    return BACKENDS[kind](input_dim, **options)
