# The forecast service as one container (Hugging Face Spaces, Render, a VPS...). The models are copied in, so build
# from a folder that has them: tools/build_hf_space.py makes one. Set FORECAST_API_TOKEN as a secret of the host.
FROM python:3.12-slim

# LightGBM needs OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user service.py features.py forecast_core.py ./
COPY --chown=user abcml ./abcml
COPY --chown=user artifacts/models/v2-deploy-synthetic-v3 ./models/v2
COPY --chown=user artifacts/run-next-day-42 ./models/v1

USER user
ENV MODEL_V2_DIR=/app/models/v2 MODEL_DIR=/app/models/v1 PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn service:app --host 0.0.0.0 --port ${PORT}"]
