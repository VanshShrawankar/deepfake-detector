"""The free-Space version of the API, with a stand-in for Hugging Face's GPU library."""

import importlib
import sys
import types

import numpy as np
import pytest

from scripts.build_space import build_space


class OutOfQuota(Exception):
    pass


@pytest.fixture
def shared_gpu(monkeypatch):
    from api import detectors, main

    class FakePredictor:
        def __init__(self, run, device):
            self.device, self.sample_rate = device, 16000
            self.cfg = {"run_name": "v1", "is_dummy": False}

        def predict(self, wave):
            return self.device

    spaces, zero = types.ModuleType("spaces"), types.ModuleType("spaces.zero")
    spaces.quota = True

    def gpu(duration):
        def wrap(task):
            def call(wave):
                if not spaces.quota:
                    raise OutOfQuota
                return task(wave)
            return call
        return wrap

    spaces.GPU = gpu
    zero.ZeroGPUException, zero.ZeroGPUMiddleware = OutOfQuota, lambda app: app
    zero.zerogpu_mode_enabled = lambda: True
    monkeypatch.setitem(sys.modules, "spaces", spaces)
    monkeypatch.setitem(sys.modules, "spaces.zero", zero)
    monkeypatch.setattr(detectors, "Predictor", FakePredictor)
    monkeypatch.setattr("models.inference.Predictor", FakePredictor)
    monkeypatch.setattr(main, "create_app", lambda detector: detector)
    monkeypatch.delitem(sys.modules, "api.shared_gpu", raising=False)
    yield importlib.import_module("api.shared_gpu"), spaces
    sys.modules.pop("api.shared_gpu", None)


def test_uses_the_gpu_and_falls_back_to_the_cpu(shared_gpu):
    module, spaces = shared_gpu
    wave = np.zeros(16000, dtype=np.float32)
    assert module.app.predict(wave) == "cuda"
    spaces.quota = False
    assert module.app.predict(wave) == "cpu"


def test_free_space_bundle(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "best.pt").write_bytes(b"model")
    out = build_space(tmp_path / "space", tmp_path / "run", free_space=True)
    readme, needs = (out / "README.md").read_text(), (out / "requirements.txt").read_text()
    assert "sdk: gradio" in readme and "app_file: app.py" in readme and "{sdk}" not in readme
    assert "torch==2.13.0" in needs and "torch==2.16" not in needs
    assert (out / "app.py").exists() and not (out / "Dockerfile").exists()
