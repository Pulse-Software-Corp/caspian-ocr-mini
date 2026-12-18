FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY . /app
RUN python -m pip install --no-cache-dir ".[pdf]" && python -m pip check \
    && useradd --uid 10001 --create-home ocr \
    && install -d -o ocr -g ocr /work
USER 10001
WORKDIR /work

ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

ENTRYPOINT ["pulse-caspian-ocr"]
