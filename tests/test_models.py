import pytest
import torch
from torch import nn

from models.backends import BACKENDS, register_backend
from models.detector import build_model, load_checkpoint, save_checkpoint


@pytest.mark.parametrize("name", ["dummy_baseline", "dummy_main"])
def test_forward_checkpoint_and_input_gradient(make_cfg, tmp_path, name):
    cfg = make_cfg(name)
    model = build_model(cfg).eval()
    wave = torch.randn(2, 16000, requires_grad=True)
    logits = model(wave)
    assert logits.shape == (2, 2)
    logits.sum().backward()
    assert wave.grad.abs().sum() > 0

    save_checkpoint(tmp_path / "m.pt", model, cfg, threshold=0.25)
    loaded, _, threshold = load_checkpoint(tmp_path / "m.pt")
    assert threshold == 0.25
    assert torch.allclose(loaded(wave), logits, atol=1e-5)


@pytest.mark.parametrize("name", ["dummy_baseline", "dummy_main"])
def test_loudness_is_not_a_cue(make_cfg, name):
    model = build_model(make_cfg(name)).eval()
    wave = 0.1 * torch.randn(2, 16000)
    assert torch.allclose(model(wave), model(0.2 * wave), atol=1e-2)


def test_frozen_frontend_trains_only_the_mix_and_head(make_cfg):
    model = build_model(make_cfg("dummy_main", "model.frontend.freeze=true")).train()
    assert not model.frontend.encoder.training
    model(torch.randn(2, 16000)).sum().backward()
    assert all(p.grad is None for p in model.frontend.encoder.parameters())
    assert model.frontend.layer_weights.grad is not None


def test_backend_can_be_swapped_from_config(make_cfg):
    @register_backend("test_custom")
    class Custom(nn.Module):
        def __init__(self, input_dim, scale):
            super().__init__()
            self.scale, self.fc = scale, nn.Linear(input_dim, 2)

        def forward(self, frames):
            return self.scale * self.fc(frames[:, 0])

    try:
        cfg = make_cfg("dummy_main", "model.backend={type: test_custom, scale: 2.0}")
        assert build_model(cfg)(torch.randn(2, 16000)).shape == (2, 2)
    finally:
        del BACKENDS["test_custom"]
