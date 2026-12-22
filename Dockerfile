FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/srv/project/src
WORKDIR /srv/project

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
COPY models ./models
COPY reports ./reports

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p logs \
    && chown appuser:appuser logs
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "car_price.api:app", "--host", "0.0.0.0", "--port", "8000"]
