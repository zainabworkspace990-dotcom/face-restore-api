FROM python:3.10-slim

# System dependencies (OpenCV & PyTorch support ke liye)
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    git \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Requirements install karein
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Basicsr patch agar zaroori hai toh execute karein
COPY . .
RUN python patch_basicsr.py || true

# Pre-download weights agar inference_codeformer script codeformer weights auto-download karti hai
# RUN python CodeFormer/inference_codeformer.py --help || true

EXPOSE 7860

CMD ["python", "app.py"]