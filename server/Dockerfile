# Dockerfile for GPT-SoVITS Engine
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y python3-pip python3-dev
COPY requirements.txt .
RUN pip install -r requirements.txt

# Create necessary directories
RUN mkdir -p /app/voice_profiles /app/weights

# Copy model weights and profiles
COPY ./voice_profiles /app/voice_profiles
COPY ./weights /app/weights

WORKDIR /app
COPY main.py .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
