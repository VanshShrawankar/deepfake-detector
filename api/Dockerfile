# Built from the folder that `python -m scripts.build_space` creates, not from the repo root.
FROM python:3.11-slim

# Hugging Face Spaces runs containers as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /home/user/app

# The extra index has CPU-only PyTorch, which saves several GB.
COPY --chown=user api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir --user -r api/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY --chown=user . .

# Load the model once now, so wav2vec2 is downloaded into the image and not at every start.
ENV RUN_DIR=model
RUN if [ -f model/best.pt ]; then \
      python -c "from models.inference import Predictor; Predictor('model', 'cpu')"; fi
ENV HF_HUB_OFFLINE=1

# Hosts such as Cloud Run choose the port through PORT.
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
