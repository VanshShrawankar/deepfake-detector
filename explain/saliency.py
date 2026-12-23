"""Which time-frequency regions pushed the model towards FAKE?

wav2vec 2.0 reads raw waveforms, so there is no spectrogram inside the model to run
Grad-CAM on. Instead the clip is written as its own STFT, X, and the model is run on
istft(X). Differentiating the fake-vs-real score with respect to X gives a gradient
for every time-frequency bin, and gradient x input estimates how much the energy in
that bin contributed. Positive values pushed towards FAKE. The method is the same for
any waveform model, so baseline and main model can be compared directly.

It is a first-order approximation: evidence about the model, not proof of tampering.

Usage:  python -m explain.saliency --run runs/main_wav2vec2 --audio clip.wav --out why.png
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter
from torch import nn

from models.detector import logits_to_score
from models.inference import Prediction, Predictor

N_FFT, HOP = 512, 160
INK, MUTED = "#1f1f1e", "#6b6a66"
# Transparent to solid orange, so the grey spectrogram stays readable underneath.
EVIDENCE = LinearSegmentedColormap.from_list(
    "evidence", [(0.92, 0.35, 0.05, 0.0), (0.92, 0.35, 0.05, 0.85)])


def compute_saliency(model: nn.Module, wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (log spectrogram in dB, fake evidence scaled 0-1), both (freq, time)."""
    # On CPU: complex STFT gradients are not dependable on every accelerator.
    model = copy.deepcopy(model).cpu().eval()
    x = torch.from_numpy(np.asarray(wave, dtype=np.float32))
    window = torch.hann_window(N_FFT)
    stft = torch.stft(x, N_FFT, HOP, window=window, return_complex=True)
    stft.requires_grad_(True)
    rebuilt = torch.istft(stft, N_FFT, HOP, window=window, length=len(x))
    fake_evidence = -logits_to_score(model(rebuilt.unsqueeze(0))).sum()
    grad, = torch.autograd.grad(fake_evidence, stft)

    contribution = (stft.detach().conj() * grad).real.clamp(min=0).numpy()
    contribution = gaussian_filter(contribution, sigma=(2, 2))
    scale = np.percentile(contribution, 99.5)
    saliency = np.clip(contribution / scale, 0, 1) if scale > 0 else contribution
    spectrogram = 20 * np.log10(stft.detach().abs().numpy() + 1e-6)
    return spectrogram, saliency


def plot_explanation(spectrogram: np.ndarray, saliency: np.ndarray, sample_rate: int,
                     title: str, start: float = 0.0) -> Figure:
    """Plain spectrogram above the same spectrogram with FAKE evidence highlighted."""
    # Object API instead of pyplot: the demo draws from worker threads.
    fig = Figure(figsize=(9, 6), dpi=130, facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 1, sharex=True)
    extent = [start, start + spectrogram.shape[1] * HOP / sample_rate, 0, sample_rate / 2000]
    vmax = spectrogram.max()
    for ax in axes:
        grey = ax.imshow(spectrogram, origin="lower", aspect="auto", extent=extent, cmap="Greys",
                         vmin=vmax - 70, vmax=vmax)
        ax.set_ylabel("Frequency (kHz)", color=MUTED)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
    overlay = axes[1].imshow(saliency, origin="lower", aspect="auto", extent=extent,
                             cmap=EVIDENCE, vmin=0, vmax=1)
    axes[0].set_title("Spectrogram", loc="left", fontsize=10, color=INK)
    axes[1].set_title("Regions that pushed the model towards FAKE", loc="left", fontsize=10,
                      color=INK)
    axes[1].set_xlabel("Time in clip (s)", color=MUTED)
    for ax, image, label in ((axes[0], grey, "Level (dB)"),
                             (axes[1], overlay, "Evidence (relative to clip)")):
        bar = fig.colorbar(image, ax=ax, pad=0.01)
        bar.set_label(label, color=MUTED)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, length=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    return fig


def explain_prediction(predictor: Predictor, prediction: Prediction) -> Figure:
    """Figure for the most fake-looking window of an already classified clip."""
    spectrogram, saliency = compute_saliency(predictor.model, prediction.window)
    frames = max(2, prediction.window_valid // HOP)  # hide repeat-padding
    title = f"Verdict: {prediction.verdict} (fake score {prediction.p_fake:.0%})"
    if predictor.cfg["is_dummy"]:
        title += " - model trained on DUMMY data"
    return plot_explanation(spectrogram[:, :frames], saliency[:, :frames], predictor.sample_rate,
                            title, prediction.window_start)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain a verdict as a highlighted spectrogram")
    parser.add_argument("--run", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", default="explanation.png")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    predictor = Predictor(args.run, args.device)
    prediction = predictor.predict_file(args.audio)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    explain_prediction(predictor, prediction).savefig(out)
    print(f"{prediction.verdict} | fake score {prediction.p_fake:.1%} | wrote {out}")


if __name__ == "__main__":
    main()
