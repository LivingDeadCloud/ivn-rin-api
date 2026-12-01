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

# Model id as a build argument; the same value is passed to the app,
# so the downloaded model and the served model can't get out of sync
ARG MODEL_ID=IVN-RIN/MedPsyNIT
ENV NER_HF_MODEL_ID=${MODEL_ID}

# Download the model at build time, as appuser, into appuser's Hugging Face cache
USER appuser
RUN python -c "import os; from transformers import AutoTokenizer, AutoModelForTokenClassification; m = os.environ['NER_HF_MODEL_ID']; AutoTokenizer.from_pretrained(m); AutoModelForTokenClassification.from_pretrained(m)"

# At runtime never contact Hugging Face: use only the files inside the image
ENV HF_HUB_OFFLINE=1

# Code last (owned by root, read-only for appuser)
COPY app/ ./app/

EXPOSE 8000
CMD ["fastapi", "run", "app/main.py", "--port", "8000"]