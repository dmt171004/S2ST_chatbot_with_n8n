FROM python:3.11-slim

WORKDIR /app

# system deps for librosa/soundfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    ffmpeg \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

ENV PYTHONUNBUFFERED=1

# By default run the CLI help so container can be used directly or via `docker run image -- --input /path/to/file`
CMD ["python", "main.py", "--help"]
