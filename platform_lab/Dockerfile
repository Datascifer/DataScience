FROM python:3.12-slim
WORKDIR /app
COPY requirements-platform.txt .
RUN pip install --no-cache-dir -r requirements-platform.txt
COPY platform_lab platform_lab
RUN python -m platform_lab.pipeline
USER 65534
CMD ["uvicorn", "platform_lab.service:app", "--host", "0.0.0.0", "--port", "8000"]
