FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app AEGIS_DATA_DIR=/app/data AEGIS_LOG_DIR=/app/logs
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt "mcp>=1.9.0" "fastapi>=0.110.0" "uvicorn>=0.29.0"
COPY aegis_agent ./aegis_agent
COPY scripts/serve_console.py ./scripts/serve_console.py
COPY skills/run-review ./skills/run-review
RUN groupadd --gid 10001 aegis-agent \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin aegis-agent \
    && mkdir -p /app/data /app/logs \
    && chown -R 10001:10001 /app
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "scripts/serve_console.py", "--host", "0.0.0.0", "--port", "8000", "--db", "/app/data/harness.db"]
