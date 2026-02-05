# ============================================================
# Cloud-Native Arrhythmia Monitoring - Inference Container
# ============================================================

# Base image (SageMaker-compatible)
FROM python:3.10-slim

# ------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# SageMaker-required environment variables
ENV MODEL_DIR=/opt/ml/model
ENV CODE_DIR=/opt/ml/code

# ------------------------------------------------------------
# System dependencies
# ------------------------------------------------------------
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------
# Working directory
# ------------------------------------------------------------
WORKDIR ${CODE_DIR}

# ------------------------------------------------------------
# Copy requirements and install
# ------------------------------------------------------------
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ------------------------------------------------------------
# Copy inference code
# ------------------------------------------------------------
COPY inference/ inference/
COPY models/ models/
COPY monitoring/ monitoring/

# ------------------------------------------------------------
# Expose inference port
# ------------------------------------------------------------
EXPOSE 8080

# ------------------------------------------------------------
# SageMaker entrypoint
# ------------------------------------------------------------
# SageMaker looks for a script named `predictor.py`
# and calls functions based on the inference handler
CMD ["python", "inference/predictor.py"]
