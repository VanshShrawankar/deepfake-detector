"""The terminal launcher keeps notebooks private and only turns the quick test off when asked."""

import ast
import json

import pytest

from scripts import kaggle_run as k


@pytest.mark.parametrize("step", k.SLUGS)
def test_notebooks_switch_modes_and_need_a_t4(step):
    quick, full = k.notebook(step, True), k.notebook(step, False)
    assert "QUICK_TEST = True\\n" in quick and "QUICK_TEST = False\\n" in full
    cells = ["".join(c["source"]) for c in json.loads(full)["cells"] if c["cell_type"] == "code"]
    for cell in cells:
        ast.parse(cell)
    assert "nvidia-smi" in cells[0] and '"T4" not in' in cells[0]


def test_metadata_is_private_and_attaches_what_a_step_needs():
    datasets, kernels = ["me/generated-fakes", "me/other"], ["me/train-v2-kaggle", "me/attack-and-indian-test"]
    info = k.metadata("train", "me", "train-deepfake-v3", None, None, datasets, kernels)
    assert info["is_private"] is True and info["enable_gpu"] and info["enable_internet"]
    assert "me/generated-fakes" in info["dataset_sources"] and "me/other" not in info["dataset_sources"]
    assert info["kernel_sources"] == ["me/train-v2-kaggle", "me/make-indian-voices",
                                      "me/attack-and-indian-test"]
    uploaded = k.metadata("test", "me", "x", None, None, [*datasets, "me/indian-voices"], kernels)
    assert "me/indian-voices" in uploaded["dataset_sources"]
    assert "me/make-indian-voices" not in uploaded["kernel_sources"]
    with pytest.raises(SystemExit, match="--v2"):
        k.metadata("test", "me", "x", None, None, datasets, ["me/unrelated"])
    assert not k.metadata("make", "me", "x", None, None, [], [])["dataset_sources"]


def test_upload_is_private(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(k, "resolve_path", lambda p: tmp_path / p)
    monkeypatch.setattr(k, "kaggle", lambda *a, **_: calls.append(a))
    with pytest.raises(SystemExit, match="missing"):
        k.upload("me")
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/indian_voices.zip").write_bytes(b"zip")
    k.upload("me")
    assert calls[0][:2] == ("datasets", "create") and not {"-u", "--public"} & set(map(str, calls[0]))


def test_quick_test_uses_the_quick_set_until_the_full_one_exists():
    datasets, kernels = [], ["me/trainv2"]
    quick = k.metadata("test", "me", "x", None, None, datasets, kernels, quick=True)
    assert quick["kernel_sources"] == ["me/trainv2", "me/make-indian-voices-quick"]
    full = k.metadata("test", "me", "x", None, None, datasets, kernels)
    assert full["kernel_sources"] == ["me/trainv2", "me/make-indian-voices"]


def test_username_comes_from_the_kaggle_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(k, "FOLDER", tmp_path)
    token = tmp_path / "access_token"
    token.write_text("x")
    token.chmod(0o644)
    monkeypatch.setattr(k, "kaggle", lambda *a, **_: "- username: me\n- auth_method: ACCESS_TOKEN\n")
    assert k.username() == "me" and token.stat().st_mode & 0o077 == 0
    monkeypatch.setattr(k, "kaggle", lambda *a, **_: "- username: None\n")
    with pytest.raises(SystemExit, match="No Kaggle token"):
        k.username()
