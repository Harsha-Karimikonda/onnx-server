FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY main.py .
COPY onnx_server ./onnx_server
RUN install -d -o 10001 -g 10001 /var/lib/onnx-server
USER 10001:10001

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "onnx_server.api:app", "--host", "0.0.0.0", "--port", "8000"]
