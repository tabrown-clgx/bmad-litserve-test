FROM nvcr.io/nvidia/pytorch:26.06-py3

# Install uv for reproducible dependency management
RUN pip install uv==0.7.12

WORKDIR /app

# Install production dependencies into system Python
ENV UV_PROJECT_ENVIRONMENT=/usr/local/lib/python3.12/dist-packages
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Copy application source
COPY src/ ./src/

# Ensure src is importable as a package
ENV PYTHONPATH=/app

EXPOSE 8080

CMD ["python", "-m", "src.api"]
