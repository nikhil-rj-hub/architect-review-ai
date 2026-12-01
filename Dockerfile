FROM python:3.11-slim

WORKDIR /app

# Install dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and fixtures
COPY app/ ./app/
COPY fixtures/ ./fixtures/

# Create data directory for SQLite (overridden by volume mount in production)
RUN mkdir -p /data

ENV APP_ENV=production
ENV PYTHONUNBUFFERED=1
ENV PORT=8000
ENV DATABASE_URL=sqlite:////data/app.db

EXPOSE ${PORT}

# Single Uvicorn worker, bound to 0.0.0.0, port from $PORT
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
