FROM python:3.11-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    playwright install chromium --with-deps

FROM base AS builder
COPY catalog/ catalog/
COPY app/config.py app/config.py
RUN test -f catalog/catalog.json || (echo "catalog.json missing!" && exit 1)
RUN python catalog/embedder.py

FROM base AS runtime
COPY --from=builder /app/catalog/catalog.json catalog/catalog.json
COPY --from=builder /app/catalog/faiss_index catalog/faiss_index
COPY app/ app/
COPY prompts/ prompts/
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
