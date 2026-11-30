FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3-pip \
    && ln -sf /usr/bin/python3.12 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first (layer cache)
COPY requirements_webapp.txt .
RUN pip install --no-cache-dir -r requirements_webapp.txt

# Copy webapp
COPY webapp/ webapp/

# Cache volume for model weights + HF cache
VOLUME /app/cache

EXPOSE 8080

CMD ["python", "webapp/app.py"]
