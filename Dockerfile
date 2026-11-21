FROM python:3.13-slim

WORKDIR /app
# Installing only the inference dependencies
COPY requirements-serving.txt .
RUN python -m pip install --no-cache-dir -r requirements-serving.txt

# Copying only the serving source code
COPY src/recs/__init__.py ./recs/__init__.py
COPY src/recs/serve.py ./recs/serve.py
COPY src/recs/api.py ./recs/api.py
COPY src/recs/db.py ./recs/db.py
COPY src/recs/metrics.py ./recs/metrics.py

# Directory for the externally mounted model
RUN mkdir -p /app/models

# Preventing Python from writing .pyc files to disk and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

EXPOSE 8888
CMD ["uvicorn", "recs.api:app", "--host", "0.0.0.0", "--port", "8888"]