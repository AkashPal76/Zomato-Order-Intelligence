FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1

WORKDIR /app

# Dependencies first so this layer is cached; CPU-only PyTorch keeps the image small.
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu" -r requirements.txt

COPY . .
RUN useradd --create-home --uid 10001 appuser && mkdir -p logs && chown -R appuser /app/logs
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
