FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    "mcp[cli]" \
    fastembed \
    qdrant-client \
    uvicorn \
    starlette

COPY mcp_server.py .

# Pre-download BAAI/bge-small-en-v1.5 ONNX model (~67MB, no torch required)
RUN python3 -c "from fastembed import TextEmbedding; list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warmup']))"

EXPOSE 8765
CMD ["python3", "mcp_server.py"]
