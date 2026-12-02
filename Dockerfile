# Smart Vision AI - container image (CPU inference).
#
#   docker build -t smart-vision-ai .
#   docker run --rm -p 8000:8000 --env-file .env.docker smart-vision-ai
#
# The container listens on 0.0.0.0, so the app requires ACCESS_TOKEN (and, with
# ENVIRONMENT=production, SECRET_KEY + HTTPS via TRUST_PROXY). See docs/DEPLOYMENT.md, section D.
# Container disks are usually wiped on redeploy: use STORAGE_BACKEND=supabase for lasting analytics.

# bookworm pinned so the apt package names below stay valid
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Shared libraries that the opencv-python wheel needs on a slim image
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY run.py .
COPY backend ./backend
COPY frontend ./frontend
COPY database ./database

# Download the default + fallback YOLO ONNX models at build time, so the container
# starts without internet access and never re-downloads on restart.
RUN python -c "from backend.app.vision.model_files import resolve_model as r; r('yolo26n.onnx'); r('yolo11n.onnx')"

# Run as an unprivileged user; it only needs to write the SQLite folder.
RUN useradd --create-home --uid 10001 app \
 && mkdir -p /app/data \
 && chown app:app /app/data
USER app

ENV HOST=0.0.0.0 \
    PORT=8000 \
    ALLOW_MODEL_DOWNLOAD=false
EXPOSE 8000

CMD ["python", "run.py"]
