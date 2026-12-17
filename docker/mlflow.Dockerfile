FROM python:3.11-slim

RUN pip install --no-cache-dir "mlflow>=3,<4" "psycopg[binary]" psycopg2-binary boto3
