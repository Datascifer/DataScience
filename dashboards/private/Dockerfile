FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app/private
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY manage.py .
COPY current current
COPY ledger ledger
RUN CURRENT_MODE=local DJANGO_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(56))')" python manage.py collectstatic --noinput
USER 10001:10001
EXPOSE 8000
CMD ["gunicorn", "current.wsgi:application", "--bind=0.0.0.0:8000", "--no-control-socket", "--workers=2", "--timeout=30"]
