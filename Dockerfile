FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-dev git ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch with CUDA
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install dependencies
RUN pip3 install --no-cache-dir \
    runpod \
    diffusers>=0.35.0 \
    transformers \
    accelerate \
    safetensors \
    peft \
    sentencepiece \
    protobuf \
    Pillow \
    imageio[ffmpeg] \
    huggingface_hub

WORKDIR /app
COPY handler.py /app/

CMD ["python3", "-u", "handler.py"]
