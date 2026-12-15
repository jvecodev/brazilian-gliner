"""Camada do modelo: janelas para textos longos, posições, thresholds. Usa um modelo falso."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from brgliner.labels import MODEL_LABELS
from brgliner.model import Model, windows
from brgliner.spans import Span


class FakeExtractor:
    """Acha "Maria" (person, 0,9) e 11 dígitos seguidos (cpf, 0,4) e grava o que recebeu."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def batch_extract_entities(self, texts, entity_types, **kwargs):
        self.calls.append(list(texts))
        assert set(entity_types) == set(MODEL_LABELS)
        results = []
        for text in texts:
            entities = {label: [] for label in entity_types}
            for pattern, label, score in ((r"Maria", "person", 0.9), (r"\d{11}", "cpf", 0.4)):
                for m in re.finditer(pattern, text):
                    entities[label].append(
                        {"text": m.group(), "start": m.start(), "end": m.end(), "confidence": score}
                    )
            results.append({"entities": entities})
        return results


def long_text(n_words: int) -> str:
    """Um "Maria" a cada 7 palavras, para cair em todas as posições das janelas."""
    return " ".join("Maria" if i % 7 == 0 else f"palavra{i}" for i in range(n_words))


def test_short_text_is_one_window():
    text = "Maria mora aqui."
    assert len(windows(text)) == 1
    assert windows(text)[0].start == 0 and windows(text)[0].end == len(text)
    assert len(windows("")) == 1


@pytest.mark.parametrize("n_words", [151, 200, 270, 271, 500, 1003])
def test_windows_cover_the_text_without_gaps(n_words):
    text = long_text(n_words)
    ws = windows(text, size=150, overlap=30)
    assert len(ws) > 1
    assert ws[0].own_start == 0 and ws[-1].own_end == len(text)
    assert ws[-1].end == len(text)
    for a, b in zip(ws, ws[1:], strict=False):
        assert a.own_end == b.own_start  # miolos encostados: sem buraco, sem repetição
        assert b.start < a.end  # vizinhas se sobrepõem
    for w in ws:
        assert len(text[w.start : w.end].split()) <= 150
        assert w.start <= w.own_start < w.own_end <= w.end or w.own_end == len(text)


def test_windows_reject_overlap_smaller_than_two_spans():
    with pytest.raises(ValueError):
        windows("x", size=150, overlap=10)


def test_long_text_finds_each_entity_once_with_right_offsets():
    text = long_text(1000)
    fake = FakeExtractor()
    spans = Model(fake).predict(text)
    expected = [m.start() for m in re.finditer("Maria", text)]
    assert [s.start for s in spans] == expected
    assert all(text[s.start : s.end] == s.text == "Maria" for s in spans)
    assert len(fake.calls) == 1 and len(fake.calls[0]) > 1  # várias janelas, numa chamada só


def test_threshold_global_and_per_label():
    text = "Maria, cpf 52998224725."
    assert {s.label for s in Model(FakeExtractor()).predict(text)} == {"person"}  # cpf 0,4 < 0,5
    model = Model(FakeExtractor(), threshold={"cpf": 0.3})
    assert Model(FakeExtractor(), threshold=0.3).predict(text) == model.predict(text)
    assert model.predict(text)[1] == Span(11, 22, "cpf", "52998224725", 0.4)


def test_threshold_rejects_labels_the_model_does_not_predict():
    with pytest.raises(ValueError, match="processo_cnj"):
        Model(FakeExtractor(), threshold={"processo_cnj": 0.5})


def test_batch_keeps_texts_apart():
    texts = ["Maria chegou.", "", long_text(400)]
    result = Model(FakeExtractor()).predict_batch(texts)
    assert [len(r) for r in result] == [1, 0, len(re.findall("Maria", texts[2]))]


ADAPTER = Path("data/runs/brgliner-lora-v1/best")


@pytest.mark.model
@pytest.mark.skipif(not ADAPTER.exists(), reason="adapter treinado não está nesta máquina")
def test_real_adapter_detects_name_and_cpf():
    model = Model.from_pretrained(str(ADAPTER))
    text = "Eu, Maria Souza, CPF 529.982.247-25, moro na Rua das Flores, 42."
    labels = {(s.label, s.text) for s in model.predict(text)}
    assert ("person", "Maria Souza") in labels
    assert ("cpf", "529.982.247-25") in labels
