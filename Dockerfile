# Dockerfile for the FastAPI churn prediction API
#
# Build: docker build -t telco-churn-api .
# Run:   docker run -p 8000:8000 telco-churn-api
#
# WHY python:3.10-slim?
#   The slim variant strips unnecessary tools (man pages, apt caches, etc.)
#   resulting in a ~3x smaller image than the full python:3.10 image.
#   Smaller images = faster deployment, less attack surface.

FROM python:3.10-slim

WORKDIR /app

# Install system dependencies needed for some Python packages
# build-essential: needed by some packages that compile C extensions
# curl: used by the HEALTHCHECK command
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first and install dependencies.
# WHY COPY requirements.txt BEFORE source code?
#   Docker builds in layers. If we change only source code (not requirements),
#   Docker uses the cached pip install layer — much faster rebuilds.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, config, and pre-trained model artifacts
COPY src/ ./src/
COPY app/ ./app/
COPY config/ ./config/
COPY setup.py .

# Create outputs directory (model files mounted as volume in compose)
RUN mkdir -p outputs/models outputs/plots outputs/reports outputs/logs

# Install package in editable mode so 'from src.xxx import ...' works
RUN pip install -e . --no-deps --quiet

# Run as non-root user for security
# WHY? If the container is compromised, the attacker can't use root privileges
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Health check: Docker will mark the container unhealthy if /health fails
# docker-compose uses this to wait for the API before starting Streamlit
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run with uvicorn (ASGI server for FastAPI)
# --host 0.0.0.0: listen on all interfaces (required inside container)
# --workers 1: single worker for simple deployment (use gunicorn for production)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
