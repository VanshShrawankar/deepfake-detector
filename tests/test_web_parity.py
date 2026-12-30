"""The website prepares and judges audio in TypeScript. It must agree with the Python code."""

import json
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from data.audio import fix_length, resample
from models.calibration import Calibration
from utils.config import REPO_ROOT

NODE = shutil.which("node")
LENGTH = 1000


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_website_matches_python(tmp_path):
    rng = np.random.default_rng(0)
    cases = [(8000, 8001, 1), (11025, 9000, 1), (16000, 3300, 1), (22050, 9999, 2),
             (44100, 12345, 2), (48000, 10240, 1), (16000, 700, 1), (16000, 8240, 1)]
    waves = [rng.normal(0, 0.2, (channels, n)).astype(np.float32) for _, n, channels in cases]
    waves.append(np.zeros((1, 9000), np.float32))
    rates = [rate for rate, *_ in cases] + [16000]

    files, file_rates = [], []
    for rate in (8000, 16000, 22050, 44100, 48000):
        for kind in ("wav", "mp3"):
            path = tmp_path / f"{rate}.{kind}"
            sf.write(path, rng.normal(0, 0.1, rate), rate, format=kind.upper())
            files.append(str(path))
            file_rates.append(rate)

    rules = [Calibration(0.5, -1.0, 2.0), Calibration.at(-0.05)]
    judged = [(s, rule) for rule in rules for s in (-80.0, -1.0, -0.99, -0.05, 0.5, 0.51, 2.0, 2.1)]
    done = subprocess.run(
        [NODE, "scripts/parity.mjs"], cwd=REPO_ROOT / "web", capture_output=True, text=True,
        input=json.dumps({"waves": [w.tolist() for w in waves], "rates": rates, "files": files,
                          "judged": [(s, r.to_dict()) for s, r in judged], "length": LENGTH}))
    if "ERR_UNKNOWN_FILE_EXTENSION" in done.stderr:
        pytest.skip("this Node.js can't run TypeScript")
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)

    for wave, rate, theirs in zip(waves, rates, out["resampled"]):
        ours = resample(wave.mean(axis=0), rate, 16000)
        assert len(ours) == len(theirs)
        # torchaudio computes its filter in float32, which rounds a little for odd rates.
        np.testing.assert_allclose(theirs, ours, atol=4e-5)

    for wave, theirs in zip(waves, out["windows"]):
        chunks = [wave[0][i:i + LENGTH] for i in range(0, wave.shape[1], LENGTH)]
        if len(chunks) > 1 and len(chunks[-1]) < LENGTH // 4:  # as in models/inference.py
            chunks.pop()
        assert len(chunks) == len(theirs)
        for i, (chunk, window) in enumerate(zip(chunks, theirs)):
            np.testing.assert_array_equal(np.float32(window["samples"]), fix_length(chunk, LENGTH))
            assert window["start"] == i * LENGTH / 16000 and window["seconds"] == len(chunk) / 16000

    short = [w.shape[1] < 8000 for w in waves[:-1]]
    assert out["problems"] == ["short" if s else None for s in short] + ["silent"]
    assert out["rates"] == file_rates
    for (score, rule), theirs in zip(judged, out["judged"]):
        assert (theirs["verdict"], theirs["leaning"]) == (rule.verdict(score), rule.leaning(score))
        assert theirs["fakeScore"] == pytest.approx(rule.fake_score(score))
