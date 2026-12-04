FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Run as a non-root user (uid 1000, which Hugging Face Spaces also require).
# WORKDIR would create the app dir as root; create it owned by the user so the index can be written.
RUN useradd -m -u 1000 user && mkdir -p /home/user/app && chown user:user /home/user/app
WORKDIR /home/user/app

COPY --chown=user pyproject.toml constraints.txt ./
COPY --chown=user rag ./rag
COPY --chown=user backend ./backend
COPY --chown=user data ./data
# The qdrant extra: dense vectors are served from Qdrant Cloud (P1e part 3).
RUN pip install -c constraints.txt ".[qdrant]"

# Build the index as the runtime user so it is readable at runtime. Needs no API key.
USER user
RUN python -m rag.build_index

# Bake the embedding model into the image (data/dense holds the corpus vectors, built
# offline with the same model), then run offline with one ONNX thread (D15).
RUN python -m rag.embed --download --cache-dir /home/user/app/models
ENV HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MODEL_CACHE_DIR=/home/user/app/models

EXPOSE 7860
# Render sets PORT at runtime; 7860 is the default elsewhere (local docker run, HF Spaces).
CMD ["sh", "-c", "exec uvicorn backend.app:build_app --factory --host 0.0.0.0 --port ${PORT:-7860}"]
