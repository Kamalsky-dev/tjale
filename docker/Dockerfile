# CPU image: screening API and D5 scoring. Built and smoke-tested on Linux in CI.
#   docker build -f docker/Dockerfile -t tjale .
#   docker run -p 8000:8000 tjale                                # /health and /score
#   docker run -p 8000:8000 -v "$PWD/data:/app/data:ro" tjale    # plus the screening layer
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TJALE_DATA_DIR=/app/data
# CPU-only PyTorch first: the default Linux wheel brings several GB of CUDA libraries
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir -e ".[api,dl]"  # editable: config/ sits next to the source

EXPOSE 8000
CMD ["uvicorn", "tjale.api:app", "--host", "0.0.0.0", "--port", "8000"]
