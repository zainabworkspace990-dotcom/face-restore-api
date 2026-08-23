FROM python:3.10-slim

# System dependencies (OpenCV & PyTorch support ke liye)
RUN apt-get update && apt-get install -y
ffmpeg
libsm6
libxext6
git
libgl1
&& rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN echo "version = '1.4.2'" > CodeFormer/basicsr/version.py && echo "gitsha = 'unknown'" >> CodeFormer/basicsr/version.py

RUN python patch_basicsr.py || true
EXPOSE 7860

CMD ["python", "app.py"]