# IVN-RIN NER API

A REST API that serves an Italian biomedical Named Entity Recognition (NER) model, built to bring one of my open-source [IVN-RIN models](https://huggingface.co/IVN-RIN) (100k+ downloads on Hugging Face) from research to a production-style service.

Given a clinical text in Italian, the API returns the recognized entities (e.g. drug treatments, diagnoses), with their position in the text and a confidence score.

> **Work in progress.** This project is being extended step by step with Docker, tests and CI/CD,
> cloud deployment on AWS, model registry and monitoring (see [Roadmap](#roadmap)).

## Model

The model is [MedPsyNIT](https://huggingface.co/IVN-RIN/MedPsyNIT), built on top of [BioBIT](https://huggingface.co/IVN-RIN/bioBIT), and developed in my research on information extraction from Italian clinical notes: we created [PsyNIT](https://huggingface.co/datasets/IVN-RIN/PsyNIT), the first Italian neuropsychiatric NER dataset, and combined it with three external datasets to train a multicenter model (F1-score 84.77%, precision 83.16%, recall 86.44%).

- **Model:** [`IVN-RIN/MedPsyNIT`](https://huggingface.co/IVN-RIN/MedPsyNIT)
- **Paper:** Crema C. et al., ["Advancing Italian biomedical information extraction with transformers-based models: Methodological insights and multicenter practical application"](https://doi.org/10.1016/j.jbi.2023.104557), *Journal of Biomedical Informatics*, 148, 104557 (2023)
- **Task:** token classification (NER) on Italian clinical text
- **Entity types:**
    - *Diagnosis and comorbidities*
    - *Cognitive symptoms*
    - *Neuropsychiatric symptoms*
    - *Drug treatment*
    - *Medical assessment*

## Features

- `POST /ner`: extracts entities from a text, returns JSON with label, text span, character offsets and score
- `GET /health`: health check endpoint, for load balancers and post-deploy smoke tests
- **Input validation** with Pydantic: empty, blank or too long texts (> 5,000 characters) are rejected with `422`
- **Long texts:** inputs over the model's 512-token limit are processed with a sliding window (`stride`),
  so entities at the end of long clinical notes are not lost
- **Error handling:** model failures return a generic `500`, with the details logged server-side only
- **Interactive API documentation (OpenAPI)**, generated automatically at `/docs`
- Runs on **CPU**

## Quick start

Requirements: Python 3.12, Linux or macOS.

```bash
git clone https://github.com/LivingDeadCloud/ivn-rin-api.git
cd ivn-rin-api
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
fastapi dev app/main.py
```

The model (~440 MB) is downloaded from Hugging Face on the first start, then cached.

The API is available at `http://127.0.0.1:8000`, the interactive documentation at `http://127.0.0.1:8000/docs`.

## Run with Docker

The image includes the model, so the container starts without network access to Hugging Face.

```bash
docker compose up --build -d     # build and start in the background
docker compose ps                # status, including the health check
docker compose logs -f           # follow the logs
docker compose down              # stop and remove
```

Without Compose:

```bash
docker build -t ivn-rin-api .
docker run --rm -p 8000:8000 ivn-rin-api
```

Configuration is in `compose.yaml` (`environment:` section), see [Configuration](#configuration).

## Usage

### Health check

```bash
curl http://127.0.0.1:8000/health
```

Response:

```json
{"status": "ok", "model": "IVN-RIN/MedPsyNIT"}
```

### Extract entities

```bash
curl -X POST http://127.0.0.1:8000/ner \
  -H "Content-Type: application/json" \
  -d '{"text": "Il paziente presenta cefalea e assume paracetamolo 1000 mg."}'
```

Response:

```json
{
  "entities": [
    {
      "label": "TRATTAMENTO FARMACOLOGICO",
      "text": "paracetamolo",
      "score": 0.9711,
      "start": 38,
      "end": 50
    }
  ]
}
```

`start` and `end` are character offsets in the input text: `text[start:end]` is the entity.

### Errors

| Status | When |
|---|---|
| `422` | Missing, empty or blank `text`, or longer than 5,000 characters |
| `500` | Unexpected model failure |

## Configuration

Settings are read from environment variables (or a `.env` file, see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `NER_HF_MODEL_ID` | `IVN-RIN/MedPsyNIT` | Hugging Face model to serve |
| `NER_DEVICE` | `cpu` | Device for inference |
| `NER_MAX_TEXT_CHARS` | `5000` | Maximum input length (characters) |
| `NER_STRIDE` | `128` | Token overlap between windows for long texts |
| `NER_LOG_LEVEL` | `INFO` | Logging level |

Logs contain only request sizes and timings, never the input text.

## Tech stack

Python, FastAPI, Pydantic, Hugging Face Transformers, PyTorch (CPU), Docker, Docker Compose.

## Dependencies

Direct dependencies are listed in `requirements.in`. `requirements.txt` is a lock file with the exact version of
every package, generated with [pip-tools](https://github.com/jazzband/pip-tools): Docker and local installs use it,
so every environment is identical. To update the dependencies:

```bash
pip install pip-tools
pip-compile --upgrade requirements.in -o requirements.txt
```

then run the tests and commit both files.

## Roadmap

- [x] REST API around the model, with validation, error handling and health check
- [x] Docker image
- [ ] Tests (`pytest`) and CI with GitHub Actions
- [ ] Deployment on AWS (ECR, ECS Fargate)
- [ ] Experiment tracking and model registry with MLflow
- [ ] Continuous deployment from GitHub Actions to AWS
- [ ] Monitoring: structured logs, metrics, data drift

## Citation

If you use this model, please cite:

```bibtex
@article{CREMA2023104557,
  title   = {Advancing Italian biomedical information extraction with transformers-based models: Methodological insights and multicenter practical application},
  author  = {Crema, Claudio and Buonocore, Tommaso Mario and Fostinelli, Silvia and Parimbelli, Enea and Verde, Federico and Fundar{\`o}, Cira and Manera, Marina and Cotta Ramusino, Matteo and Capelli, Marco and Costa, Alfredo and Binetti, Giuliano and Bellazzi, Riccardo and Redolfi, Alberto},
  journal = {Journal of Biomedical Informatics},
  volume  = {148},
  pages   = {104557},
  year    = {2023},
  doi     = {10.1016/j.jbi.2023.104557}
}
```

## Notes

Example texts in this repository are synthetic. No real patient data is used.
