"""Self-supervised speech front-end (wav2vec 2.0 / XLS-R / WavLM)."""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel, Wav2Vec2Config, Wav2Vec2Model


def normalize_waveform(wave: torch.Tensor) -> torch.Tensor:
    """Zero mean, unit variance per clip. Also removes loudness as a cue."""
    wave = wave - wave.mean(dim=-1, keepdim=True)
    return wave / torch.sqrt(wave.var(dim=-1, keepdim=True, correction=0) + 1e-7)


class SSLFrontend(nn.Module):
    """Waveform (B, samples) -> frame embeddings (B, frames, dim).

    The output is a learned softmax-weighted mix of all transformer layers:
    spoofing artefacts are often clearer in lower/middle layers than in the last.
    """

    def __init__(self, pretrained: bool = True, name: str | None = None, freeze: bool = True,
                 normalize_input: bool = True, tiny: dict | None = None):
        super().__init__()
        if pretrained:
            self.encoder = AutoModel.from_pretrained(name)
        else:
            # Random weights, for smoke tests only: no download, no useful features.
            self.encoder = Wav2Vec2Model(Wav2Vec2Config(
                conv_dim=(32,) * 7, num_conv_pos_embeddings=16,
                num_conv_pos_embedding_groups=4, **(tiny or {})))
        # Both are pretraining/fine-tuning regularisers that add run-to-run noise here.
        self.encoder.config.apply_spec_augment = False
        self.encoder.config.layerdrop = 0.0

        self.pretrained = pretrained
        self.frozen = freeze
        self.normalize_input = normalize_input
        self.output_dim = self.encoder.config.hidden_size
        self.layer_weights = nn.Parameter(torch.zeros(self.encoder.config.num_hidden_layers + 1))
        if freeze:
            # Gradients can still flow through to the *input*, which explain/ relies on.
            self.encoder.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()  # keep dropout off in a frozen encoder
        return self

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if self.normalize_input:
            wave = normalize_waveform(wave)
        hidden = self.encoder(wave, output_hidden_states=True).hidden_states
        weights = self.layer_weights.softmax(dim=0)
        return sum(w * h for w, h in zip(weights, hidden))
