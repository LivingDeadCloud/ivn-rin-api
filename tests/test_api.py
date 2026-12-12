import pytest
from transformers import AutoTokenizer

from app.config import settings

# Every test in this file uses the model: mark them all as "model"
pytestmark = pytest.mark.model

SENTENCE = "Il paziente presenta cefalea e assume paracetamolo 1000 mg."


# --- Simple endpoints ---------------------------------------------------------


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": settings.hf_model_id}


def test_root_redirects_to_docs(client):
    # Do not follow the redirect: we want to check the redirect itself
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


# --- /ner: normal behaviour ----------------------------------------------------


def test_ner_finds_the_drug(client):
    response = client.post("/ner", json={"text": SENTENCE})
    assert response.status_code == 200
    texts = [entity["text"] for entity in response.json()["entities"]]
    assert any("paracetamolo" in text for text in texts)


def test_entity_offsets_match_the_original_text(client):
    entities = client.post("/ner", json={"text": SENTENCE}).json()["entities"]
    assert entities  # otherwise the loop below would check nothing
    for entity in entities:
        # start/end must point to the entity in the text that was sent
        assert SENTENCE[entity["start"] : entity["end"]] == entity["text"]
        assert 0 <= entity["score"] <= 1


# --- /ner: invalid requests ------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"text": ""},  # empty
        {"text": "   "},  # blank
        {},  # missing field
        {"txt": "cefalea"},  # wrong field name
        {"text": 123},  # wrong type
    ],
)
def test_invalid_body_returns_422(client, body):
    response = client.post("/ner", json=body)
    assert response.status_code == 422


def test_too_long_text_returns_422(client):
    response = client.post("/ner", json={"text": "a" * (settings.max_text_chars + 1)})
    assert response.status_code == 422


# --- /ner: regression test for silent truncation (S1 Gio) -------------------------


def test_entity_beyond_512_tokens_is_found(client):
    # Varied filler without entities (repeated identical sentences confuse the model),
    # then the sentence with the entity at the very end
    filler = " ".join(
        f"Alla visita numero {i} il paziente riferisce di stare bene e di dormire regolarmente."
        for i in range(1, 41)
    )
    text = filler + " " + SENTENCE

    # Guard: the test only makes sense if the text really exceeds the model limit
    tokenizer = AutoTokenizer.from_pretrained(settings.hf_model_id)
    assert len(tokenizer(text)["input_ids"]) > 512

    entities = client.post("/ner", json={"text": text}).json()["entities"]
    drugs = [entity for entity in entities if "paracetamolo" in entity["text"]]
    assert drugs, "entity at the end of a long text was lost: is stride still used?"
    assert drugs[0]["start"] > len(filler)


# --- /ner: model failure -----------------------------------------------------------


def test_inference_error_returns_500(client, monkeypatch):
    def broken_predict(text):
        raise RuntimeError("simulated failure")

    # Replace the model's predict with a broken one, only for this test
    monkeypatch.setattr(client.app.state.ner, "predict", broken_predict)

    response = client.post("/ner", json={"text": SENTENCE})
    assert response.status_code == 500
    assert response.json() == {"detail": "Model inference failed"}