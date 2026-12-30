"""HTTP API for the website: POST /predict with an audio clip.

Usage:  MOCK_MODE=1 uvicorn api.main:app --port 8000
        RUN_DIR=runs/main_wav2vec2 uvicorn api.main:app --port 8000

Environment variables:
  RUN_DIR          run folder holding best.pt (default runs/main_wav2vec2_finetune)
  MOCK_MODE        1 = made-up results, no trained model needed
  ALLOWED_ORIGINS  comma-separated sites that may call the API from a browser
  DEVICE           cpu (default), cuda, mps or auto

Clips are held in memory while they are analysed and are never written to disk or logged.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.formparsers import MultiPartParser

from api.audio import MAX_SECONDS, ClipTooLong, UnsupportedAudio, decode_clip
from api.detectors import Busy, MockDetector, ModelDetector

MAX_BYTES = 10 * 1024 * 1024
MULTIPART_OVERHEAD = 64 * 1024
VERSION_FILE = Path(__file__).parent.parent / "VERSION"
VERSION = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else "dev"

# Starlette moves uploads over 1 MB to a temporary file. Requests are capped below this
# value, so raising it keeps every clip in memory.
MultiPartParser.spool_max_size = MAX_BYTES + 2 * MULTIPART_OVERHEAD


class PredictionResponse(BaseModel):
    verdict: Literal["REAL", "FAKE", "UNSURE"]
    leaning: Literal["REAL", "FAKE"] = Field(description="The better guess, also when unsure")
    score: float = Field(description="Raw detection score; higher means more likely real")
    threshold: float = Field(description="Leans FAKE when score is at or below this")
    unsure_low: float = Field(description="UNSURE when score is above this ...")
    unsure_high: float = Field(description="... and at or below this")
    fake_score: float = Field(description="0-1, where 0.5 is the threshold; not calibrated")
    confidence: float = Field(description="0.5-1, in the leaning; not calibrated")
    spectrogram_png: str = Field(description="Base64 PNG, FAKE evidence highlighted")
    processing_ms: int
    duration_seconds: float
    windows: int = Field(description="4-second windows the score was averaged over")
    model: str
    mock: bool = Field(description="True: this result is made up")
    is_dummy: bool = Field(description="True: the model was trained on noise, not speech")


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str = Field(description="Set by scripts/deploy_space.py")
    model: str
    mock: bool
    is_dummy: bool
    max_seconds: int = MAX_SECONDS
    max_bytes: int = MAX_BYTES


def env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


def create_app(detector=None) -> FastAPI:
    """Build the app. Without ``detector``, one is made from the environment at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.detector = detector or (
            MockDetector() if env_flag("MOCK_MODE") else
            ModelDetector(os.getenv("RUN_DIR", "runs/main_wav2vec2_finetune"),
                          os.getenv("DEVICE", "cpu")))
        yield

    app = FastAPI(title="Deepfake Detector API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=allowed_origins(),
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/", include_in_schema=False)
    def index() -> dict:
        return {"service": "Deepfake Detector API", "docs": "/docs", "health": "/health"}

    @app.get("/health")
    def health(request: Request) -> Health:
        d = request.app.state.detector
        return Health(version=VERSION, model=d.name, mock=d.mock, is_dummy=d.is_dummy)

    # A plain function, so the slow work runs in a worker thread and /health stays responsive.
    # The size limit is set here and not on the app, where refusals would miss their CORS header.
    @app.post("/predict", max_body_size=MAX_BYTES + MULTIPART_OVERHEAD)
    def predict(request: Request, response: Response, file: UploadFile) -> PredictionResponse:
        started = time.perf_counter()
        response.headers["Cache-Control"] = "no-store"
        d = request.app.state.detector
        data = file.file.read(MAX_BYTES + 1)
        if not data:
            raise HTTPException(400, "That file is empty.")
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"That file is too big. The limit is {MAX_BYTES >> 20} MB.")
        try:
            wave = decode_clip(data, d.sample_rate)
            result = d.analyse(wave)
        except UnsupportedAudio as err:
            raise HTTPException(415, str(err)) from None
        except ClipTooLong as err:
            raise HTTPException(413, str(err)) from None
        except Busy as err:
            raise HTTPException(503, str(err)) from None
        except ValueError as err:  # too short or silent
            raise HTTPException(422, str(err)) from None
        return PredictionResponse(
            verdict=result.verdict, leaning=result.leaning, score=result.score,
            threshold=result.calibration.threshold, unsure_low=result.calibration.unsure_low,
            unsure_high=result.calibration.unsure_high,
            fake_score=result.fake_score, confidence=result.confidence,
            spectrogram_png=result.spectrogram_png(),
            processing_ms=round((time.perf_counter() - started) * 1000),
            duration_seconds=round(len(wave) / d.sample_rate, 2), windows=result.windows,
            model=d.name, mock=d.mock, is_dummy=d.is_dummy)

    return app


app = create_app()
