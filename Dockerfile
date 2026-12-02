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
RUN pip install -c constraints.txt .

# Build the index as the runtime user so it is readable at runtime. Needs no API key.
USER user
RUN python -m rag.build_index

EXPOSE 7860
# Render sets PORT at runtime; 7860 is the default elsewhere (local docker run, HF Spaces).
CMD ["sh", "-c", "exec uvicorn backend.app:build_app --factory --host 0.0.0.0 --port ${PORT:-7860}"]
