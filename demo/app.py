"""Local Gradio demo: upload or record audio, get a verdict and an explanation.

Usage:  python demo/app.py --run runs/main_wav2vec2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python demo/app.py`

import gradio as gr  # noqa: E402
import soundfile as sf  # noqa: E402

from explain.saliency import explain_prediction  # noqa: E402
from models.calibration import UNSURE  # noqa: E402
from models.inference import Predictor  # noqa: E402

ABOUT = ("Checks whether a voice clip sounds **real** or **AI-generated**. Audio is processed on "
         "this computer.\n\nThis is a research prototype and it makes mistakes. If a call asks "
         "for money or codes, hang up and ring back on a number you already trust.")
DUMMY_BANNER = "### ⚠️ This model was trained on dummy noise. Its verdicts are meaningless."


def figure_to_image(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def analyse(predictor: Predictor, audio_path: str | None):
    """Return (verdict markdown, class confidences, explanation image)."""
    if not audio_path:
        raise gr.Error("Upload or record a clip first.")
    try:
        prediction = predictor.predict_file(audio_path)
    except sf.LibsndfileError:
        raise gr.Error("Can't read this file. Please use WAV, FLAC, MP3 or OGG.") from None
    except ValueError as err:
        raise gr.Error(str(err)) from None

    image = figure_to_image(explain_prediction(predictor, prediction))
    n = len(prediction.window_scores)
    detail = (f"Averaged over {n} windows; the picture shows the most suspicious one."
              if n > 1 else "Based on one window of audio.")
    if prediction.verdict == UNSURE:
        headline = f"UNSURE: too close to call, leaning {prediction.leaning}"
    else:
        headline = f"{prediction.verdict}: {prediction.confidence:.0%} confidence"
    summary = f"## {headline}\n{detail}"
    return summary, {"FAKE": prediction.p_fake, "REAL": 1 - prediction.p_fake}, image


def build_app(predictor: Predictor) -> gr.Blocks:
    with gr.Blocks(title="Deepfake Detector", analytics_enabled=False) as app:
        gr.Markdown("# Deepfake Detector: is this voice real?\n" + ABOUT)
        if predictor.cfg["is_dummy"]:
            gr.Markdown(DUMMY_BANNER)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                 label="Voice clip")
                button = gr.Button("Analyse", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                confidence = gr.Label(label="Model confidence (not a calibrated probability)")
        image = gr.Image(label="Why: spectrogram with FAKE evidence highlighted")
        button.click(lambda path: analyse(predictor, path), audio, [verdict, confidence, image],
                     api_name="analyse")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="runs/main_wav2vec2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    try:
        predictor = Predictor(args.run, args.device)
    except FileNotFoundError as err:
        sys.exit(str(err))
    # Localhost only: clips may be private calls.
    build_app(predictor).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
