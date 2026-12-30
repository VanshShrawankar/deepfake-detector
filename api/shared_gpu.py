"""The API on a free Hugging Face "ZeroGPU" Space, which lends out a GPU a few seconds at a time.

The free GPU time runs out each day. After that, or if no GPU is free, the Space's own
processor does the work: slower, with the same result. scripts/build_space.py copies this file
to the Space as app.py. Settings: RUN_DIR (default model).
"""

from __future__ import annotations

import os

import spaces  # must come before anything that imports torch
import uvicorn
from spaces.zero import ZeroGPUException, ZeroGPUMiddleware, zerogpu_mode_enabled

from api.detectors import ModelDetector
from api.main import create_app
from models.inference import Prediction, Predictor

GPU_SECONDS = 10  # longest one clip may hold the GPU; only the time used is counted


class SharedGpuDetector(ModelDetector):
    """Verdicts on the shared GPU, or the CPU without one. The picture is always drawn on the CPU."""

    def __init__(self, run_dir: str, gpu: bool):
        super().__init__(run_dir, "cpu")
        self.gpu_predict = None
        if gpu:
            on_gpu = Predictor(run_dir, "cuda")

            def gpu_predict(wave) -> Prediction:
                return on_gpu.predict(wave)

            self.gpu_predict = spaces.GPU(duration=GPU_SECONDS)(gpu_predict)

    def predict(self, wave) -> Prediction:
        if self.gpu_predict is not None:
            try:
                return self.gpu_predict(wave)
            except ZeroGPUException as err:
                print(f"No shared GPU ({type(err).__name__}); using the CPU", flush=True)
        return super().predict(wave)


# Loaded here and not at start-up: the GPU library needs the model in place before that.
app = ZeroGPUMiddleware(create_app(
    SharedGpuDetector(os.getenv("RUN_DIR", "model"), gpu=zerogpu_mode_enabled())))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
