FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY . ./ml_monitoring
COPY prometheus ./prometheus
RUN mkdir -p /app/artifacts
EXPOSE 8000
CMD ["sh", "-c", "python -m ml_monitoring && uvicorn ml_monitoring.api:app --host 0.0.0.0 --port 8000"]
