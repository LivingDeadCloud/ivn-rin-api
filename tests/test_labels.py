import pytest

from app.model import normalize_label


def test_begin_label_is_converted():
    assert normalize_label("TRATTAMENTO FARMACOLOGICO (B)") == "B-TRATTAMENTO FARMACOLOGICO"


def test_inside_label_is_converted():
    assert normalize_label("TRATTAMENTO FARMACOLOGICO (I)") == "I-TRATTAMENTO FARMACOLOGICO"


def test_outside_label_is_unchanged():
    assert normalize_label("O") == "O"


# One test function, run once for each pair (input, expected output)
@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("DIAGNOSI E COMORBIDITA (B)", "B-DIAGNOSI E COMORBIDITA"),
        ("SINTOMI COGNITIVI (I)", "I-SINTOMI COGNITIVI"),
        ("B-ALREADY BIO", "B-ALREADY BIO"),  # already in BIO format: unchanged
        ("NAME (X)", "NAME (X)"),  # only B and I are tags
        ("NAME(B)", "NAME(B)"),  # the space before "(" is required
    ],
)
def test_normalize_label_cases(label, expected):
    assert normalize_label(label) == expected
