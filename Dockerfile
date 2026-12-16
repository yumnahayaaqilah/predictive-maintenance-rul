FROM python:3.11-slim
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Trained model files from the GitHub release named after MODEL_VERSION in src/config.py
ARG MODEL_URL=https://github.com/yumnahayaaqilah/predictive-maintenance-rul/releases/download/lstm-ensemble-v1
RUN mkdir artifacts
ADD --chmod=644 \
    $MODEL_URL/lstm_seed42.pt \
    $MODEL_URL/lstm_seed43.pt \
    $MODEL_URL/lstm_seed44.pt \
    $MODEL_URL/half_widths.json \
    artifacts/

COPY configs/ configs/
COPY src/ src/

RUN useradd --no-create-home api
USER api

# One thread per request: the LSTMs are small, and splitting them made /predict 8x slower
ENV OMP_NUM_THREADS=1

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]