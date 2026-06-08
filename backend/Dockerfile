# Production Dockerfile for Afaan Oromo Chatbot Backend
FROM python:3.10-slim as builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install dependencies to a virtual environment for security and sizing optimization
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install packages (using CPU torch explicitly to minimize container size)
RUN pip install --no-cache-dir -r requirements.txt

# Final production stage
FROM python:3.10-slim

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Expose API port
EXPOSE 8000

# Copy application codes
COPY ./app ./app
COPY ./data ./data

# Command to execute FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
