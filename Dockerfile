FROM nvcr.io/nvidia/pytorch:26.06-py3

WORKDIR /app

# Create a venv that inherits system site-packages (torch, torchvision from NGC)
# and install remaining production deps into it.
RUN python3 -m venv /opt/venv --system-site-packages
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir litserve==0.2.17 google-cloud-storage>=2.18.0

# Copy application source
COPY src/ ./src/

# Ensure src is importable as a package
ENV PYTHONPATH=/app

EXPOSE 8080

CMD ["python", "-m", "src.api"]
