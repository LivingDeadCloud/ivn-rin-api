import logging
import re
import time

from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)

# The model uses labels like "TRATTAMENTO FARMACOLOGICO (B)", but the pipeline's
# aggregation only understands the standard BIO scheme: "B-TRATTAMENTO FARMACOLOGICO".
_LABEL_RE = re.compile(r"^(?P<name>.+) \((?P<tag>[BI])\)$")


def normalize_label(label: str) -> str:
    """Convert "NAME (B)" / "NAME (I)" to "B-NAME" / "I-NAME"; leave other labels unchanged."""
    match = _LABEL_RE.match(label)
    if match is None:
        return label
    return f"{match['tag']}-{match['name']}"


class NerModel:
    """Loads the NER model once and runs inference."""

    def __init__(self, model_id: str, device: str, stride: int) -> None:
        start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForTokenClassification.from_pretrained(model_id)

        # Rename the labels (only the names: the weights are untouched)
        id2label = {i: normalize_label(label) for i, label in model.config.id2label.items()}
        model.config.id2label = id2label
        model.config.label2id = {label: i for i, label in id2label.items()}

        self._pipe = pipeline(
            "token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="first", # word-level: label of the first sub-token of each word
            device=device,
        )
        self.model_id = model_id
        self.stride = stride
        logger.info(
            "Model %s loaded in %.1f s. Labels: %s",
            model_id,
            time.perf_counter() - start,
            sorted(set(id2label.values())),
        )

    def predict(self, text: str) -> list[dict]:
        """Return the entities found in text, with plain Python types (JSON-ready)."""
        results = self._pipe(text, stride=self.stride)
        return [
            {
                "label": r["entity_group"],
                # Span from the original text: r["word"] comes from the tokenizer
                "text": text[r["start"] : r["end"]],
                # numpy types are not JSON-serializable: convert to Python types
                "score": round(float(r["score"]), 4),
                "start": int(r["start"]),
                "end": int(r["end"]),
            }
            for r in results
        ]