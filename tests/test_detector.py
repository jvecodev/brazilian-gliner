"""Detector: regex + modelo + fusão. O modelo é falso (sem GPU), exceto no teste marcado `model`."""

from __future__ import annotations

from pathlib import Path

import pytest

from brgliner import Anonymizer, Detector, Span
from brgliner.model import Model


class FakeExtractor:
    """Acha "Maria Souza" como pessoa e diz que um número de CNH é CPF (erro típico da v1)."""

    def batch_extract_entities(self, texts, entity_types, **kwargs):
        results = []
        for text in texts:
            entities = {label: [] for label in entity_types}
            for piece, label in (("Maria Souza", "person"), ("66048764770", "cpf")):
                if piece in text:
                    start = text.index(piece)
                    entities[label].append(
                        {
                            "text": piece,
                            "start": start,
                            "end": start + len(piece),
                            "confidence": 0.9,
                        }
                    )
            results.append({"entities": entities})
        return results


TEXT = "Maria Souza, CNH 66048764770, autos 0000001-91.2024.8.26.0100."


def test_regex_only_needs_no_model():
    spans = Detector.regex_only().detect(TEXT)
    assert [s.label for s in spans] == ["cnh", "processo_cnj"]  # sem modelo, o nome passa


def test_detector_fuses_model_and_regex():
    spans = Detector(Model(FakeExtractor())).detect(TEXT)
    assert [(s.label, s.text) for s in spans] == [
        ("person", "Maria Souza"),
        ("cnh", "66048764770"),  # a fusão corrige o "cpf" do modelo pelo DV
        ("processo_cnj", "0000001-91.2024.8.26.0100"),
    ]
    assert all(isinstance(s, Span) for s in spans)


def test_batch_matches_single():
    detector = Detector(Model(FakeExtractor()))
    texts = [TEXT, "", "nada aqui"]
    assert detector.detect_batch(texts) == [detector.detect(t) for t in texts]


def test_detect_then_anonymize():
    detector = Detector(Model(FakeExtractor()))
    out = Anonymizer("tag").apply(TEXT, detector.detect(TEXT))
    assert out == "[PERSON], CNH [CNH], autos [PROCESSO_CNJ]."


ADAPTER = Path("data/runs/brgliner-lora-v1/best")


@pytest.mark.model
@pytest.mark.skipif(not ADAPTER.exists(), reason="adapter treinado não está nesta máquina")
def test_real_detector_end_to_end():
    detector = Detector.from_pretrained(str(ADAPTER))
    text = "Eu, Maria Souza, CPF 529.982.247-25, moro na Rua das Flores, 42."
    out = Anonymizer("tag").apply(text, detector.detect(text))
    assert out == "Eu, [PERSON], CPF [CPF], moro na [ADDRESS]."
