"""Shared fixtures: dummy corpora in a temp folder and configs pointing at them."""

import pytest

from scripts.make_dummy_data import make_all
from utils.config import REPO_ROOT, load_config


@pytest.fixture(scope="session")
def dummy_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("dummy")
    make_all(root)
    return root


@pytest.fixture(scope="session")
def make_cfg(dummy_root, tmp_path_factory):
    """Factory for dummy configs whose inputs and outputs all live in temp folders."""
    out = tmp_path_factory.mktemp("out")

    def factory(name: str, *overrides: str) -> dict:
        return load_config(REPO_ROOT / "configs" / f"{name}.yaml", [
            "device=cpu",
            f"output.runs_dir={out / 'runs'}",
            f"output.results_dir={out / 'results'}",
            f"data.datasets.asvspoof2019_la.root={dummy_root / 'LA'}",
            f"data.datasets.in_the_wild.root={dummy_root / 'release_in_the_wild'}",
            f"data.datasets.wavefake.root={dummy_root / 'generated_audio'}",
            f"data.datasets.wavefake.real_root={dummy_root / 'LJSpeech-1.1' / 'wavs'}",
            "eval.bootstrap=20", *overrides])
    return factory
