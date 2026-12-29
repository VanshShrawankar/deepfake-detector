import pytest
import torch
from torch import nn
from transformers import AutoModel, Wav2Vec2Config, Wav2Vec2Model

from models.backends import BACKENDS, register_backend
from models.calibration import Calibration
from models.detector import build_model, load_checkpoint, save_checkpoint
from train.train import build_optimizer


@pytest.mark.parametrize("name", ["dummy_baseline", "dummy_main"])
def test_forward_checkpoint_and_input_gradient(make_cfg, tmp_path, name):
    cfg = make_cfg(name)
    model = build_model(cfg).eval()
    wave = torch.randn(2, 16000, requires_grad=True)
    logits = model(wave)
    assert logits.shape == (2, 2)
    logits.sum().backward()
    assert wave.grad.abs().sum() > 0

    save_checkpoint(tmp_path / "m.pt", model, cfg, Calibration.at(0.25))
    loaded, _, calibration = load_checkpoint(tmp_path / "m.pt")
    assert calibration == Calibration.at(0.25)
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


@pytest.fixture
def fake_download(monkeypatch):
    """Stand in for the pretrained model: the same tiny 3-layer encoder on every download."""
    config = Wav2Vec2Config(conv_dim=(32,) * 7, num_conv_pos_embeddings=16,
                            num_conv_pos_embedding_groups=4, hidden_size=32, num_hidden_layers=3,
                            num_attention_heads=2, intermediate_size=64)

    def from_pretrained(name):
        with torch.random.fork_rng():
            torch.manual_seed(0)
            return Wav2Vec2Model(config)
    monkeypatch.setattr(AutoModel, "from_pretrained", from_pretrained)


def test_fine_tuning_changes_and_saves_only_the_top_layers(make_cfg, fake_download, tmp_path):
    cfg = make_cfg("main_wav2vec2_finetune", "model.frontend.train_top_layers=1")
    model = build_model(cfg).train()
    layers = model.frontend.encoder.encoder.layers
    assert [layer.training for layer in layers] == [False, False, True]
    before = {k: v.clone() for k, v in model.state_dict().items()}

    optimizer = build_optimizer(model, cfg)
    head, encoder = optimizer.param_groups
    assert (head["lr"], encoder["lr"]) == (1e-3, 1e-5)
    assert {id(p) for p in encoder["params"]} == {id(p) for p in layers[2].parameters()}
    model(torch.randn(2, 16000)).logsumexp(dim=1).sum().backward()
    optimizer.step()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    encoder_changed = {k for k in changed if k.startswith("frontend.encoder.")}
    assert encoder_changed
    assert all(k.startswith("frontend.encoder.encoder.layers.2.") for k in encoder_changed)

    # The fine-tuned layer must survive a save, while the downloadable rest is left out.
    save_checkpoint(tmp_path / "m.pt", model, cfg, Calibration.at(0.0))
    saved = torch.load(tmp_path / "m.pt", weights_only=True)["state_dict"]
    assert changed <= set(saved)
    assert not any(k.startswith("frontend.encoder.encoder.layers.0.") for k in saved)
    wave = torch.randn(2, 16000)
    loaded, _, _ = load_checkpoint(tmp_path / "m.pt")
    assert torch.allclose(loaded(wave), model.eval()(wave), atol=1e-5)


@pytest.mark.parametrize("override", ["model.frontend.train_top_layers=9",
                                      "model.frontend.freeze=false"])
def test_invalid_fine_tuning_settings_are_rejected(make_cfg, fake_download, override):
    with pytest.raises(ValueError, match="train_top_layers"):
        build_model(make_cfg("main_wav2vec2_finetune", override))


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
