"""Turn a trained run into ONNX files small enough to run in a web browser.

The exported model takes one 16 kHz window, shape (1, samples), and returns its score, where
higher means more likely real. Loudness normalisation is part of the model, so the website only
has to resample and cut the audio.

Three versions: fp32 (as trained), int8 (8-bit weights, the smallest) and fp16.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.detector import logits_to_score

INPUT, OUTPUT = "audio", "score"
PRECISIONS = ("int8", "fp16")


class WindowScorer(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return logits_to_score(self.model(audio))


def export_fp32(model: nn.Module, samples: int, path: Path) -> Path:
    scorer = WindowScorer(model.cpu()).eval()
    example = torch.randn(1, samples) * 0.1
    program = torch.onnx.export(scorer, (example,), dynamo=True, opset_version=21, verbose=False,
                                input_names=[INPUT], output_names=[OUTPUT], optimize=True)
    program.save(path)
    return path


def convert(fp32: Path, precision: str, path: Path) -> Path:
    import onnx

    model = onnx.load(fp32)
    if precision == "int8":
        # Only the weights are rounded; sums are still done in floating point. That keeps
        # accuracy, and unlike older int8 formats it also runs on WebGPU.
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)
        quantizer = MatMulNBitsQuantizer(model, bits=8, block_size=32, is_symmetric=True,
                                         accuracy_level=4)
        quantizer.process()
        model = quantizer.model.model
    elif precision == "fp16":
        from onnxruntime.transformers.float16 import convert_float_to_float16
        model = convert_float_to_float16(model, keep_io_types=True)
    else:
        raise ValueError(f"Unknown precision {precision!r}; choose from {PRECISIONS}")
    onnx.save(model, path)
    return path


class OnnxScorer:
    """Scores windows with an exported file, one at a time as the website does."""

    def __init__(self, path: Path):
        import onnxruntime

        self.session = onnxruntime.InferenceSession(str(path),
                                                    providers=["CPUExecutionProvider"])

    def __call__(self, windows: np.ndarray) -> np.ndarray:
        return np.array([self.session.run([OUTPUT], {INPUT: w[None].astype(np.float32)})[0].item()
                         for w in windows])
