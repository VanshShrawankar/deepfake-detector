"""Exporting a model for the website and publishing it."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.calibration import Calibration
from models.detector import build_model, save_checkpoint
from scripts import export_web_model as exporter
from scripts.publish_model import publish
from utils.config import REPO_ROOT, load_config

NODE = shutil.which("node")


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
    assert "fp16" not in checks  # int8 was good enough
    assert (tmp_path / "out" / info["file"]).stat().st_size == info["bytes"]
    assert info["test_only"] and info["calibration"]["unsure_high"] == 0.2

    monkeypatch.setattr(exporter, "choose_precision", lambda checks: "fp16")
    exporter.export_web_model(tmp_path, "v0", sources={"x": ()}, out=tmp_path / "out")
    checks = json.loads((tmp_path / "out" / "check.json").read_text())
    assert checks["fp16"]["x"]["largest_score_change"] < 0.05
    assert [f.name for f in (tmp_path / "out").glob("*.onnx")] == ["model.fp16.onnx"]


def test_publish_fills_in_the_card_and_never_replaces_a_version(tmp_path):
    check = {"clips": 1000, "eer_pytorch": 0.03, "eer": 0.031, "same_verdict": 0.999}
    info = {"file": "model.int8.onnx", "bytes": 99e6, "precision": "int8", "test_only": False,
            "calibration": {"threshold": -1.5}}
    (tmp_path / "model.json").write_text(json.dumps(info))
    (tmp_path / "check.json").write_text(json.dumps({"int8": {"In-the-Wild": check}}))
    calls, exists = [], False

    def run(*args, check=True):
        if args[1] == "view":
            return SimpleNamespace(returncode=0 if exists else 1)
        calls.append((args, Path(args[args.index("--notes-file") + 1]).read_text()))
        return SimpleNamespace(stdout="https://example.org/release\n")

    assert publish("v1", tmp_path, "a/b", run) == "https://example.org/release"
    (args, card), = calls
    assert args[:3] == ("release", "create", "model-v1")
    assert [Path(a).name for a in args[-3:]] == ["model.int8.onnx", "model.json", "check.json"]
    assert "{{" not in card and "| In-the-Wild | 1,000 | 3.00% | 3.10% | 99.9% |" in card
    assert "Never use it as proof that audio is real" in card

    exists = True
    with pytest.raises(ValueError, match="already exists"):
        publish("v1", tmp_path, "a/b", run)
    (tmp_path / "model.json").write_text(json.dumps({**info, "test_only": True}))
    with pytest.raises(ValueError, match="test-only"):
        publish("v1", tmp_path, "a/b", run)


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_site_build_splits_and_checks_the_model(tmp_path):
    data = np.random.default_rng(0).bytes(17 * 1024 * 1024)
    export, site = tmp_path / "export", tmp_path / "site"
    export.mkdir()
    (site / "lib").mkdir(parents=True)
    (site / "lib" / "model.json").write_text('{"repo": "a/b", "version": "v1"}')
    info = {"name": "x", "file": "m.onnx", "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}
    (export / "m.onnx").write_bytes(data)
    (export / "model.json").write_text(json.dumps(info))

    def build():
        return subprocess.run([NODE, str(REPO_ROOT / "web/scripts/fetch-model.mjs")], cwd=site,
                              env={**os.environ, "MODEL_DIR": str(export)}, capture_output=True)

    assert build().returncode == 0
    out = site / "public" / "model"
    parts = json.loads((out / "model.json").read_text())["parts"]
    assert len(parts) == 2 and b"".join((out / p["file"]).read_bytes() for p in parts) == data

    (export / "model.json").write_text(json.dumps({**info, "sha256": "0" * 64}))
    assert b"damaged" in build().stderr
