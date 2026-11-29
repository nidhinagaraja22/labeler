# ---- stage 1: build the frontend into static files
FROM node:22-slim AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- stage 2: the app
FROM python:3.12-slim-bookworm

# system libraries OpenCV loads at import time
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch. The default Linux build bundles CUDA and is several GB larger,
# and a container on a laptop has no GPU to use it with.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Weights are part of the image, so the app works offline once built. Any
# already in backend/weights (a fine-tuned detector, say) are copied in, and
# the two pretrained ones are downloaded if missing.
ENV LABELER_WEIGHTS=/app/weights
COPY backend/weights/ weights/
COPY backend/get_weights.py .
RUN python get_weights.py

COPY backend/app app
COPY --from=frontend /src/dist static

ENV LABELER_DATA=/data \
    LABELER_STATIC=/app/static \
    YOLO_CONFIG_DIR=/tmp
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
