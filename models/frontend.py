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

    ``freeze`` keeps the encoder as downloaded. ``train_top_layers: N`` then makes an
    exception for its last N transformer layers.
    """

    def __init__(self, pretrained: bool = True, name: str | None = None, freeze: bool = True,
                 normalize_input: bool = True, tiny: dict | None = None,
                 train_top_layers: int = 0):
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

        n_layers = len(self.encoder.encoder.layers)
        if not 0 <= train_top_layers <= n_layers:
            raise ValueError(f"train_top_layers must be 0 to {n_layers}, got {train_top_layers}")
        if train_top_layers and not freeze:
            raise ValueError("train_top_layers needs freeze: true, "
                             "because freeze: false already trains every layer")
        self.first_trained_layer = n_layers - train_top_layers
        for layer in self._trained_layers():
            layer.requires_grad_(True)

    def _trained_layers(self):
        """Layers that are trained although the rest of the encoder is frozen."""
        return self.encoder.encoder.layers[self.first_trained_layer:]

    def frozen_keys(self) -> set[str]:
        """State-dict names, within this module, of encoder weights that never change."""
        if not self.frozen:
            return set()
        trained = tuple(f"encoder.encoder.layers.{i}." for i in
                        range(self.first_trained_layer, len(self.encoder.encoder.layers)))
        return {k for k in self.state_dict()
                if k.startswith("encoder.") and not k.startswith(trained)}

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()  # keep dropout off in frozen layers
            for layer in self._trained_layers():
                layer.train(mode)
        return self

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if self.normalize_input:
            wave = normalize_waveform(wave)
        hidden = self.encoder(wave, output_hidden_states=True).hidden_states
        weights = self.layer_weights.softmax(dim=0)
        return sum(w * h for w, h in zip(weights, hidden))
