"""Partes do fine-tuning que rodam sem GPU: esquema de rótulos, dados e métrica de validação."""

from __future__ import annotations

import json

import pytest

from brgliner.labels import MODEL_LABELS
from brgliner.spans import Span
from brgliner_data.evaluation import DESCRIPTIONS
from brgliner_data.finetune import (
    entity_types,
    examples_from_records,
    load_records,
    predictions_from_results,
    validation_metrics,
)

TEXT = "Maria Souza, CPF 529.982.247-25."
RECORD = {
    "input": TEXT,
    "output": {
        "entities": {
            **{label: [] for label in MODEL_LABELS},
            "person": [{"text": "Maria Souza", "start": 0, "end": 11}],
            "cpf": [{"text": "529.982.247-25", "start": 17, "end": 31}],
        }
    },
}


@pytest.fixture
def jsonl(tmp_path):
    path = tmp_path / "val.jsonl"
    path.write_text(json.dumps(RECORD, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def test_entity_types_modes():
    assert entity_types("rotulo") == list(MODEL_LABELS)
    schema = entity_types("descricao")
    assert schema["cpf"] == DESCRIPTIONS["cpf"]
    assert "processo_cnj" not in schema  # só regex: o modelo não aprende
    with pytest.raises(ValueError):
        entity_types("outro")


def test_load_records_adds_descriptions_only_in_description_mode(jsonl):
    [plain] = load_records(jsonl, "rotulo")
    assert "entity_descriptions" not in plain["output"]
    [described] = load_records(jsonl, "descricao")
    descriptions = described["output"]["entity_descriptions"]
    assert set(descriptions) == set(MODEL_LABELS)
    assert described["output"]["entities"] == RECORD["output"]["entities"]


def test_examples_from_records_numbers_texts_without_uid(jsonl):
    [example] = examples_from_records(load_records(jsonl, "rotulo"))
    assert example.uid == "0"
    assert [s.label for s in example.spans] == ["person", "cpf"]


def test_validation_metrics_from_model_output(jsonl):
    examples = examples_from_records(load_records(jsonl, "rotulo"))
    results = [
        {
            "entities": {
                "person": [{"text": "Maria Souza", "start": 0, "end": 11, "confidence": 0.9}],
                "cpf": [{"text": "529.982.247-25", "start": 17, "end": 31, "confidence": 0.3}],
            }
        }
    ]
    predictions = predictions_from_results(examples, results)
    assert predictions["0"][0] == Span(0, 11, "person", "Maria Souza", 0.9)
    metrics = validation_metrics(examples, predictions, threshold=0.5)  # o CPF fica abaixo
    assert metrics["eval_recall"] == 0.5
    assert metrics["eval_f1_gen"] == 1.0
    assert metrics["eval_f1_ids"] == 0.0
    assert metrics["eval_leak"] == 0.5
