"""Exporting a model for the website and publishing it."""

import json

import numpy as np
import pytest
import torch

from models.calibration import Calibration
from models.detector import build_model, save_checkpoint
from scripts import export_web_model as exporter
from scripts.publish_model import publish
from utils.config import load_config


def test_int8_is_dropped_when_it_changes_the_eer():
    def checks(change):
        return {"int8": {"a": {"eer_change": 0.0}, "b": {"eer_change": change}}, "fp16": {}}
    assert exporter.choose_precision(checks(0.005)) == "int8"
    assert exporter.choose_precision(checks(-0.006)) == "fp16"


def test_export_gives_the_same_scores(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    cfg = load_config("configs/dummy_main.yaml")
    torch.manual_seed(0)
    save_checkpoint(tmp_path / "best.pt", build_model(cfg), cfg, Calibration(0.1, 0.0, 0.2))
    rng = np.random.default_rng(0)
    windows = rng.normal(0, 0.1, (8, cfg["data"]["clip_samples"])).astype(np.float32)
    monkeypatch.setattr(exporter, "fixed_sample",
                        lambda *_: (windows, np.array([0, 1] * 4)))
    info = exporter.export_web_model(tmp_path, "v0", sources={"x": ()}, out=tmp_path / "out")
    checks = json.loads((tmp_path / "out" / "check.json").read_text())
    assert checks["int8"]["x"]["largest_score_change"] < 0.05
    assert checks["fp16"]["x"]["largest_score_change"] < 0.05
    assert (tmp_path / "out" / info["file"]).stat().st_size == info["bytes"]
    assert info["test_only"] and info["calibration"]["unsure_high"] == 0.2


class FakeHub:
    def __init__(self):
        self.uploads = {}

    def whoami(self):
        return {"name": "someone"}

    def create_repo(self, repo, **options):
        self.repo, self.options = repo, options

    def upload_folder(self, path_in_repo, **options):
        self.uploads[path_in_repo] = options

    def upload_file(self, path_in_repo, path_or_fileobj, **options):
        self.uploads[path_in_repo] = path_or_fileobj.decode()


def test_publish_fills_in_the_card_and_keeps_the_site_version(tmp_path):
    check = {"clips": 1000, "eer_pytorch": 0.03, "eer": 0.031, "same_verdict": 0.999}
    info = {"file": "model.int8.onnx", "bytes": 99e6, "precision": "int8", "test_only": False,
            "calibration": {"threshold": -1.5}}
    (tmp_path / "model.json").write_text(json.dumps(info))
    (tmp_path / "check.json").write_text(json.dumps({"int8": {"In-the-Wild": check}}))
    site = tmp_path / "site.json"
    site.write_text('{"repo": "", "version": "v0"}')
    hub = FakeHub()
    assert publish("v1", "x", hub, tmp_path, site) == "https://huggingface.co/someone/x"
    assert hub.options["private"] is False
    card = hub.uploads["README.md"]
    assert "{{" not in card and "| In-the-Wild | 1,000 | 3.00% | 3.10% | 99.9% |" in card
    assert "Never use it as proof that audio is real" in card
    assert json.loads(site.read_text()) == {"repo": "someone/x", "version": "v0"}

    (tmp_path / "model.json").write_text(json.dumps({**info, "test_only": True}))
    with pytest.raises(ValueError, match="test-only"):
        publish("v1", "x", hub, tmp_path, site)
