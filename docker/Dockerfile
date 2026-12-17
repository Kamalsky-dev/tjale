# CPU image: pipeline + screening API.
#   docker build -f docker/Dockerfile -t tjale .
#   docker run -p 8000:8000 -v %cd%/data:/app/data:ro tjale
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TJALE_DATA_DIR=/app/data
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir -e ".[api]"  # editable: config/ sits next to the source

EXPOSE 8000
CMD ["uvicorn", "tjale.api:app", "--host", "0.0.0.0", "--port", "8000"]
