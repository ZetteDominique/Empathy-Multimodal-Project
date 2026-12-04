# Hugging Face Spaces Docker image for EMPATHY C Debugging Study
FROM python:3.12-slim

# Install gcc + standard C headers for compiling participant C code
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libc6-dev \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOST=0.0.0.0 \
    HEADLESS=1

WORKDIR /home/user/app

COPY --chown=user:user requirements-cloud.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-cloud.txt

COPY --chown=user:user . .

# Ensure writable runtime directories exist
RUN mkdir -p data/raw data/processed static/tts_cache .nicegui

EXPOSE 7860

CMD ["python", "main.py"]
