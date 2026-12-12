import pytest
from pydantic import ValidationError

from app.config import settings
from app.schemas import NerRequest


def test_valid_text_is_accepted():
    request = NerRequest(text="Il paziente presenta cefalea.")
    assert request.text == "Il paziente presenta cefalea."


def test_text_is_not_modified():
    # The validator must not strip spaces: entity offsets refer to the original text
    request = NerRequest(text="  cefalea  ")
    assert request.text == "  cefalea  "


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_or_blank_text_is_rejected(text):
    with pytest.raises(ValidationError):
        NerRequest(text=text)


def test_text_at_max_length_is_accepted():
    NerRequest(text="a" * settings.max_text_chars)


def test_text_over_max_length_is_rejected():
    with pytest.raises(ValidationError):
        NerRequest(text="a" * (settings.max_text_chars + 1))