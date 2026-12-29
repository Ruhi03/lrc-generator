FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/developer/.cache/huggingface \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 libgomp1 ffmpeg git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Keep torch/torchaudio paired for forced_align; CUDA 12.8 supports RTX 50 series.
RUN python -m pip install --no-cache-dir \
    torch==2.8.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt

RUN useradd --create-home --uid 1000 --shell /bin/bash developer \
    && mkdir -p /workspace /home/developer/.cache/huggingface \
    && chown -R developer:developer /workspace /home/developer/.cache

WORKDIR /workspace
USER developer

# Development container: downloading models and inference are explicit actions.
CMD ["sleep", "infinity"]
