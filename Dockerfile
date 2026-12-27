# Stage 1: Build React (Vite) frontend for same-origin serving
FROM node:22-alpine AS frontend-build

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ .
ENV VITE_API_BASE_URL=""
RUN npm run build

# Stage 2: Python FastAPI + RAG backend serving both API and React UI
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STATIC_DIR=/app/static \
    VECTOR_DB_PATH=/app/vector_store \
    DATA_DIR=/app/data \
    AUTO_INGEST_ON_STARTUP=true

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY backend/app ./app
COPY backend/ingest.py ./ingest.py
COPY backend/data ./data
COPY --from=frontend-build /frontend/dist /app/static

RUN mkdir -p /app/vector_store

# Hugging Face Spaces defaults to port 7860; Railway/Render override via $PORT
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
