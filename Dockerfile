FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Clone MagicAnimate
RUN git clone https://github.com/magic-research/magic-animate.git MagicAnimate

# Copy application code
COPY . .

# Download model weights
RUN mkdir -p pretrained_models/magic_animate_checkpoints && \
    wget -O pretrained_models/magic_animate_checkpoints/magic_animate.ckpt \
    https://huggingface.co/zcxu-eric/MagicAnimate/resolve/main/magic_animate.ckpt

# Create output directory
RUN mkdir -p /tmp/magic_animate

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
