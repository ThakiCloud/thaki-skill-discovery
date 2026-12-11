# thaki-memory MCP server (stdio). Not built or published by CI yet; untested.
#   docker build -t thaki-memory-mcp .
#   docker run -i --rm -v thaki-memory:/data -v hf-cache:/root/.cache/huggingface thaki-memory-mcp
# No model is baked in: the embedder downloads on the first add/search into the HF cache
# volume. Set THAKI_MEMORY_EMBEDDER=hashing for a model-free (lexical-only) store.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    THAKI_MEMORY_PATH=/data/memory.db \
    THAKI_MEMORY_DEVICE=cpu

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[onnx,mcp]"

VOLUME ["/data"]
ENTRYPOINT ["thaki-memory-mcp"]
