"""An input defence: judge several randomly changed copies of a clip and average the scores.

Each copy is moved by up to 10 ms, band-limited at a random 5 to 8 kHz (like resampling to 10 to 16 kHz)
and gets noise 20 to 30 dB below the speech. An attacker's change is tuned to one exact waveform, and these
small random changes may break it. They cost some accuracy on clean audio, which eval.defence measures.

Everything here has a gradient, so an attacker can attack straight through it (EOT), as eval.attack does.
"""

from __future__ import annotations

import torch

SHIFT = 160              # samples: 10 ms at 16 kHz
BAND = (5000.0, 8000.0)  # Hz
NOISE_SNR = (20.0, 30.0)  # dB


class Randomise:
    """One random copy per call. The same seed gives the same copies."""

    def __init__(self, sample_rate: int = 16000, seed: int = 0):
        self.sample_rate, self.seed, self.generator = sample_rate, seed, None

    def _uniform(self, n: int, low: float, high: float, like: torch.Tensor) -> torch.Tensor:
        return low + (high - low) * torch.rand(n, generator=self.generator, device=like.device, dtype=like.dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.generator is None or self.generator.device != x.device:
            self.generator = torch.Generator(device=x.device).manual_seed(self.seed)
        n, length = x.shape
        shift = torch.randint(-SHIFT, SHIFT + 1, (n, 1), generator=self.generator, device=x.device)
        index = (torch.arange(length, device=x.device)[None] - shift) % length
        x = torch.gather(x, 1, index)
        freqs = torch.fft.rfftfreq(length, 1 / self.sample_rate).to(x)
        cutoff = self._uniform(n, *BAND, x)[:, None]
        x = torch.fft.irfft(torch.fft.rfft(x) * torch.sigmoid((cutoff - freqs) / 100), n=length)
        level = x.pow(2).mean(dim=1, keepdim=True).sqrt() * 10 ** (-self._uniform(n, *NOISE_SNR, x)[:, None] / 20)
        noise = torch.randn(x.shape, generator=self.generator, device=x.device, dtype=x.dtype)
        return x + noise * level


class Defended(torch.nn.Module):
    """``model`` averaged over ``passes`` random copies. Its logits, like the model's."""

    def __init__(self, model: torch.nn.Module, passes: int = 8, sample_rate: int = 16000, seed: int = 0):
        super().__init__()
        self.model, self.passes, self.randomise = model, passes, Randomise(sample_rate, seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(self.model(self.randomise(x)) for _ in range(self.passes)) / self.passes
