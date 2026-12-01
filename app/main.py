import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.config import settings
from app.model import NerModel
from app.schemas import Entity, NerRequest, NerResponse

# Logging: level from the configuration, timestamp on every line
logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the model and keep it in app.state
    app.state.ner = NerModel(settings.hf_model_id, settings.device, settings.stride)
    yield
    # Code after "yield" would run at shutdown: nothing to clean up for now


app = FastAPI(title="IVN-RIN NER API", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    # Visitors opening the base URL land on the interactive docs
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": settings.hf_model_id}


@app.post("/ner", response_model=NerResponse)
def extract_entities(payload: NerRequest, request: Request) -> NerResponse:
    ner: NerModel = request.app.state.ner
    start = time.perf_counter()
    try:
        results = ner.predict(payload.text)
    except Exception:
        logger.exception("NER inference failed")
        raise HTTPException(status_code=500, detail="Model inference failed")

    elapsed_ms = (time.perf_counter() - start) * 1000
    # Log sizes and timing only, never the text: it may contain patient data
    logger.info("NER: %d chars, %d entities, %.0f ms", len(payload.text), len(results), elapsed_ms)
    return NerResponse(entities=[Entity(**r) for r in results])