"""The Space deploy script, against a stand-in for the Hugging Face API."""

from types import SimpleNamespace

import pytest

from scripts import deploy_space
from utils.config import REPO_ROOT


class FakeHub:
    def __init__(self, stages, exists=False):
        self.stages, self.exists, self.created, self.uploaded = list(stages), exists, None, None

    def whoami(self):
        return {"name": "someone"}

    def repo_exists(self, repo, repo_type):
        return self.exists

    def create_repo(self, repo, **options):
        self.created = (repo, options)

    def upload_folder(self, **options):
        self.uploaded = options
        assert (options["folder_path"] / "model" / "best.pt").exists()
        self.version = (options["folder_path"] / "VERSION").read_text()

    def get_space_runtime(self, repo):
        stage, self.live = self.stages.pop(0)
        return SimpleNamespace(stage=stage)

    def space_info(self, repo):
        return SimpleNamespace(host="https://someone-x.hf.space", private=False)


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "best.pt").write_bytes(b"model")
    build = deploy_space.build_space
    monkeypatch.setattr(deploy_space, "build_space", lambda _, r, **options: build(
        tmp_path / "space", r, **options))
    monkeypatch.setattr(deploy_space.time, "sleep", lambda _: None)
    return tmp_path / "run"


def test_new_space_is_free_and_waits_for_the_new_version(run, capsys, monkeypatch):
    hub = FakeHub([("RUNNING", "old"), ("BUILDING", "old"), ("RUNNING", "new")])
    monkeypatch.setattr(deploy_space, "health", lambda url, token: {
        "model": "v1", "version": hub.version if hub.live == "new" else "an older one"})
    assert deploy_space.deploy(run, "x", api=hub) == "https://someone-x.hf.space"
    assert hub.created == ("someone/x", {"repo_type": "space", "space_sdk": "gradio", "private": False,
                                         "space_hardware": "zero-a10g"})
    assert not hub.stages and "PUBLIC" in capsys.readouterr().out


def test_existing_space_keeps_its_visibility_and_errors_are_reported(run):
    hub = FakeHub([("BUILD_ERROR", "new")], exists=True)
    with pytest.raises(RuntimeError, match="BUILD_ERROR"):
        deploy_space.deploy(run, "x", api=hub)
    assert hub.created is None


def test_model_swap_is_one_line():
    source = (REPO_ROOT / "scripts" / "deploy_space.py").read_text()
    assert source.count("\nMODEL_RUN = ") == 1
    assert deploy_space.MODEL_RUN in ("runs/main_wav2vec2_finetune", "runs/main_wav2vec2_v2")
