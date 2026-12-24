# Reproducible container image for Brain Hemorrhage AI (works locally & on Hugging Face Spaces).
# Contains NO medical datasets and NO model weights (weights download from HF Hub on startup).

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HF_HOME=/tmp/hf_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU PyTorch first (small image; works on free Hugging Face Spaces & any machine).
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 torchvision==0.21.0

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 7860
CMD ["python", "app/app.py", "--host", "0.0.0.0", "--port", "7860"]
