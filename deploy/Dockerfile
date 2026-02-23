FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create necessary directories
RUN mkdir -p data/state data/cache/backtest models results/daily_reports logs

# Environment
ENV PYTHONUNBUFFERED=1
ENV TZ=America/New_York

# Health check via heartbeat file
HEALTHCHECK --interval=5m --timeout=10s --retries=3 \
    CMD python -c "import json,time; d=json.load(open('data/state/heartbeat.json')); assert time.time()-__import__('datetime').datetime.fromisoformat(d['timestamp']).timestamp()<600"

# Default: run the live trading bot in paper mode
CMD ["python", "main.py", "--paper"]
