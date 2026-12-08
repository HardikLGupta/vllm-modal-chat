# The API server's image. The same image runs locally and on Railway.
# (The GPU side has its own image, built by Modal from inference/image.py.)

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY inference ./inference
COPY shop ./shop
COPY api ./api
# Make the code readable by everyone (but writable by no one), whatever permissions the
# files had on the build machine: OneDrive, for example, saves files as owner-only.
RUN chmod -R a+rX /app && pip install . && useradd --create-home app

# Run as an unprivileged user, not root.
USER app
EXPOSE 8000

# One process, on purpose: sessions live in this process's memory.
# `exec` makes uvicorn the container's main process, so the stop signal of a redeploy
# reaches it directly and its shutdown stops every visitor's GPU.
# Railway sets PORT; locally it defaults to 8000.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
