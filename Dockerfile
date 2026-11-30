# Slim variant: same Python, without compilers and tools we don't need
FROM python:3.12-slim

# Python and pip settings for containers
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /code

# Unprivileged user to run the app (created early: this layer almost never changes)
RUN useradd --create-home --uid 1000 appuser

# Dependencies first: this layer is rebuilt only when requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code last: it changes most often
COPY app/ ./app/

# From here on, everything runs as appuser, not root
USER appuser

EXPOSE 8000
CMD ["fastapi", "run", "app/main.py", "--port", "8000"]