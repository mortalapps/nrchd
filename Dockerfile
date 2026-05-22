FROM python:3.11-slim

WORKDIR /app

# Install system deps needed by some packages (pypdf, docx, chromadb)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

COPY pyproject.toml uv.lock ./

# Install deps into the system Python (no venv needed inside Docker)
RUN uv sync --no-dev --system

COPY . .

# Persist knowledge bases and outputs as volumes
VOLUME ["/app/knowledge_bases", "/app/outputs"]

EXPOSE 8501

HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["uv", "run", "--system", "streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
