"""The HTTP API, in mock mode and with a real (toy) model. No network."""

import base64
import io
import tempfile

import numpy as np
import pytest

av = pytest.importorskip("av", reason="pip install -r api/requirements.txt")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api.audio import decode_clip  # noqa: E402
from api.detectors import MockDetector, ModelDetector  # noqa: E402
from api.main import MAX_BYTES, create_app  # noqa: E402
from scripts.build_space import build_space  # noqa: E402
from scripts.make_dummy_data import synth_clip  # noqa: E402
from train.train import train  # noqa: E402
from utils.config import resolve_path  # noqa: E402

FORMATS = {"wav": ("wav", "pcm_s16le"), "mp3": ("mp3", "libmp3lame"), "m4a": ("ipod", "aac"),
           "webm": ("webm", "libopus")}


def encode(kind: str, seconds: float = 2.0, rate: int = 48000, amplitude: float = 0.3) -> bytes:
    """A 440 Hz stereo tone in one of the accepted formats."""
    container_format, codec = FORMATS[kind]
    t = np.arange(int(seconds * rate)) / rate
    tone = np.int16(amplitude * 32767 * np.sin(2 * np.pi * 440 * t))
    buffer = io.BytesIO()
    with av.open(buffer, "w", format=container_format) as out:
        stream = out.add_stream(codec, rate=rate, layout="stereo")
        frame = av.AudioFrame.from_ndarray(np.repeat(tone, 2)[None], format="s16", layout="stereo")
        frame.sample_rate = rate
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(MockDetector(delay=0))) as c:
        yield c


def post(client, data: bytes, name: str = "clip", **kwargs):
    return client.post("/predict", files={"file": (name, data)}, **kwargs)


@pytest.mark.parametrize("kind", FORMATS)
def test_accepted_formats(client, kind):
    wave = decode_clip(encode(kind), 16000)
    assert wave.dtype == np.float32 and abs(len(wave) / 16000 - 2) < 0.1
    peak_hz = np.abs(np.fft.rfft(wave)).argmax() * 16000 / len(wave)
    assert abs(peak_hz - 440) < 2

    body = post(client, encode(kind)).json()
    assert body["mock"] is True
    assert body["leaning"] == ("FAKE" if body["fake_score"] >= 0.5 else "REAL")
    inside = body["unsure_low"] < body["score"] <= body["unsure_high"]
    assert body["verdict"] == ("UNSURE" if inside else body["leaning"])
    assert 0.5 <= body["confidence"] <= 1
    assert base64.b64decode(body["spectrogram_png"]).startswith(b"\x89PNG")


def test_same_clip_gets_the_same_mock_answer(client):
    first, second = (post(client, encode("wav")).json() for _ in range(2))
    assert first["score"] == second["score"]


@pytest.mark.parametrize("data,status", [
    (b"", 400),
    (b"%PDF-1.7 not audio", 415),
    (b"RIFF\x00\x00\x00\x00WAVEjunk", 415),
    (b"#EXTM3U\nhttp://127.0.0.1/secret\n", 415),
    (encode("wav", seconds=25, rate=8000), 413),
    (encode("wav", seconds=0.2), 422),
    (encode("wav", amplitude=0), 422),
    (b"\x00" * (MAX_BYTES + 1), 413),
    (b"\x00" * (MAX_BYTES * 2), 413)])
def test_bad_uploads_are_refused(client, data, status):
    response = post(client, data)
    assert response.status_code == status
    if len(data) < MAX_BYTES * 2:  # FastAPI refuses these before reading them, in plain text
        assert isinstance(response.json()["detail"], str)


def test_upload_never_touches_the_disk(client, monkeypatch):
    def rolled_over(self):
        raise AssertionError("upload was written to a temporary file")
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", rolled_over)
    big = encode("wav", seconds=20)
    assert len(big) > 3_000_000
    response = post(client, big)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


def test_cors(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://site.example/")
    with TestClient(create_app(MockDetector(delay=0))) as c:
        for origin, allowed in (("https://site.example", True), ("https://evil.example", False)):
            # Errors need the header too, or the browser hides the message from the page.
            for data in (encode("wav"), b"nope", b"\x00" * (MAX_BYTES * 2)):
                headers = post(c, data, headers={"Origin": origin}).headers
                assert (headers.get("access-control-allow-origin") == origin) is allowed


def test_mock_mode_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "1")
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["mock"] is True


def test_missing_model_stops_start_up(monkeypatch, tmp_path):
    monkeypatch.delenv("MOCK_MODE", raising=False)
    monkeypatch.setenv("RUN_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Train first"), TestClient(create_app()):
        pass


def test_trained_model_and_space_bundle(make_cfg, tmp_path):
    run = resolve_path(train(make_cfg("dummy_main", "run_name=api")))
    space = build_space(tmp_path / "space", run)
    assert {p.name for p in space.iterdir()} >= {"Dockerfile", "README.md", "api", "model"}
    assert not (space / "data" / "raw").exists()

    detector = ModelDetector(str(space / "model"))
    wave = np.tile(synth_clip(np.random.default_rng(0), fake=True), 3)
    expected = detector.predictor.predict(wave)
    result = detector.analyse(wave)
    assert (result.verdict, result.score) == (expected.verdict, expected.score)

    with TestClient(create_app(detector)) as c:
        body = post(c, encode("webm", seconds=6)).json()
    assert body["mock"] is False and body["is_dummy"] is True and body["model"] == "api"

    build_space(space, run)  # rebuilding its own folder is fine
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "notes.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        build_space(tmp_path / "mine", run)
