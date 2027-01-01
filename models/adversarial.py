"""Projected gradient descent (PGD) on the waveform: tiny changes that push the score one way.

The budget is a loudness: at ``snr_db`` 40 the change carries 1/10,000 of the clip's energy.
Used to attack the detector (``eval.attack``) and to train against such attacks (``train.train``).
"""

from __future__ import annotations

from typing import Callable

import torch

from data.adapters import FAKE
from models.detector import logits_to_score

# (waves) -> waves of the same shape, differentiable or straight-through
WaveTransform = Callable[[torch.Tensor], torch.Tensor]


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None]


def budget(waves: torch.Tensor, snr_db) -> torch.Tensor:
    """Largest allowed L2 norm of the change, per clip."""
    snr_db = torch.as_tensor(snr_db, dtype=waves.dtype, device=waves.device)
    return _norm(waves) * 10 ** (-snr_db.reshape(-1, 1) / 20)


def snr(waves: torch.Tensor, changed: torch.Tensor) -> torch.Tensor:
    """Loudness of the clip over the loudness of the change, in dB, per clip."""
    return 20 * torch.log10(_norm(waves) / _norm(changed - waves))[:, 0]


def apply_change(waves: torch.Tensor, change: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    """Shrink ``change`` to the budget and keep the audio in [-1, 1].

    Clamping only ever moves a sample back towards the clip, so it cannot exceed the budget.
    """
    change = change * (limit / _norm(change)).clamp(max=1)
    return (waves + change).clamp(-1, 1)


def pgd(model: torch.nn.Module, waves: torch.Tensor, labels: torch.Tensor, snr_db, steps: int,
        random_start: bool = False, transforms: list[WaveTransform] | None = None,
        step_factor: float = 2.5) -> torch.Tensor:
    """Return changed ``waves`` whose verdict is pushed away from ``labels``.

    ``transforms`` turns this into an expectation-over-transformation (EOT) attack: every step
    averages the gradient direction over all of them, so the change must work through each one. The best
    step is kept per clip, judged by the average score over the transforms.
    """
    was_training = model.training
    model.eval()  # BatchNorm must not learn from the search
    transforms = transforms or [lambda x: x]
    waves = waves.detach().clamp(-1, 1)
    limit = budget(waves, snr_db)
    # A fake should look real (score up); a real clip should look fake (score down).
    direction = torch.where(labels == FAKE, 1.0, -1.0).to(waves)
    change = torch.zeros_like(waves)
    if random_start:
        change = torch.randn_like(waves)
        change = change / _norm(change) * limit * 0.5
    best, best_gain = waves.clone(), torch.full_like(direction, -torch.inf)
    step_size = step_factor * limit / max(1, steps)
    for step in range(steps + 1):
        current = apply_change(waves, change, limit).requires_grad_(True)
        gain, grad = torch.zeros_like(direction), torch.zeros_like(waves)
        for transform in transforms:
            with torch.enable_grad():
                part = direction * logits_to_score(model(transform(current))) / len(transforms)
                if step < steps:
                    found = torch.autograd.grad(part.sum(), current)[0]
                    grad += found / _norm(found)  # or one codec's large gradient drowns the rest
            gain += part.detach()
        better = gain > best_gain
        best[better], best_gain[better] = current.detach()[better], gain[better]
        if step < steps:
            change = (current.detach() - waves) + step_size * grad / _norm(grad)
    model.train(was_training)
    return best


class AdversarialTraining:
    """From ``train.adversarial``: on a ``share`` of batches, attack the clips before learning.

    The labels stay the same, so the model learns that such a change means nothing. ``snr_db`` is
    drawn per clip from a [low, high] range.
    """

    def __init__(self, share: float, steps: int, snr_db: list[float]):
        if not 0 <= share <= 1 or steps < 1 or len(snr_db) != 2 or snr_db[0] > snr_db[1]:
            raise ValueError("train.adversarial needs a share from 0 to 1, at least 1 step and "
                             "snr_db as [low, high]")
        self.share, self.steps, self.snr_db = share, steps, snr_db

    def __call__(self, model, waves: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if torch.rand(()).item() >= self.share:
            return waves
        low, high = self.snr_db
        strength = low + (high - low) * torch.rand(len(waves))
        return pgd(model, waves, labels, strength.to(waves), self.steps, random_start=True)


def build_adversarial(cfg: dict) -> AdversarialTraining | None:
    options = cfg["train"].get("adversarial")
    return AdversarialTraining(**options) if options and options["share"] else None


def adaptive_pgd(model: torch.nn.Module, waves: torch.Tensor, labels: torch.Tensor, snr_db, steps: int,
                 transforms: list[WaveTransform], check_every: int = 5,
                 stop_gain: torch.Tensor | None = None, step_factor: float = 2.5,
                 momentum: float = 0.75) -> torch.Tensor:
    """A cheaper EOT attack for large tests: each step takes the gradient through one transform, in turn.

    ``momentum`` keeps a running sum of the last few gradients (each scaled to length 1), so the direction
    still averages over the transforms, as the full attack's does. Without it the attack was much weaker.

    Every ``check_every`` steps, and at the end, all transforms score the clips: the best step per clip is kept
    (by the average), and a clip whose score reaches ``stop_gain`` through every transform is left alone from
    then on. Gain is the score pushed in the attack's direction, as in ``pgd``.
    """
    model.eval()
    waves = waves.detach().clamp(-1, 1)
    limit = budget(waves, snr_db)
    direction = torch.where(labels == FAKE, 1.0, -1.0).to(waves)
    change = torch.zeros_like(waves)
    best, best_gain = waves.clone(), torch.full_like(direction, -torch.inf)
    active = torch.ones(len(waves), dtype=torch.bool, device=waves.device)
    heading = torch.zeros_like(waves)
    step_size = step_factor * limit / max(1, steps)
    for step in range(steps + 1):
        rows = active.nonzero()[:, 0]
        if not len(rows):
            break
        current = apply_change(waves[rows], change[rows], limit[rows])
        if step == steps or step % check_every == 0:
            with torch.no_grad():
                gains = torch.stack([direction[rows] * logits_to_score(model(t(current))) for t in transforms])
            gain = gains.mean(0)
            better = gain > best_gain[rows]
            best[rows[better]], best_gain[rows[better]] = current[better], gain[better]
            if stop_gain is not None:
                active[rows[gains.min(0).values >= stop_gain[rows]]] = False
        if step == steps:
            break
        current.requires_grad_(True)
        with torch.enable_grad():
            part = direction[rows] * logits_to_score(model(transforms[step % len(transforms)](current)))
            grad = torch.autograd.grad(part.sum(), current)[0]
        heading[rows] = momentum * heading[rows] + grad / _norm(grad)
        change[rows] = (current.detach() - waves[rows]) + step_size[rows] * heading[rows] / _norm(heading[rows])
    return best
