"""Métricas da fase 4: contagem exata, parcial, vazamento, threshold e ida e volta do arquivo."""

from __future__ import annotations

import json

import pytest

from brgliner.labels import ALL_LABELS, DESCRIPTIONS
from brgliner.spans import Span
from brgliner_data.evaluation import (
    Counts,
    Example,
    annotated_labels,
    hybrid,
    load_gold,
    read_predictions,
    resolve,
    score,
    union,
    with_regex_only,
    write_predictions,
)

TEXT = "Maria Souza, CPF 529.982.247-25, mora na Rua A, 10."
NAME = Span(0, 11, "person", "Maria Souza")
CPF = Span(17, 31, "cpf", "529.982.247-25")
ADDR = Span(41, 50, "address", "Rua A, 10")
GOLD = [Example("t1", TEXT, (NAME, CPF, ADDR))]


def test_spans_fixture_matches_text():
    for s in GOLD[0].spans:
        assert TEXT[s.start : s.end] == s.text


def test_perfect_prediction():
    report = score(GOLD, {"t1": list(GOLD[0].spans)})
    total = report.group("exact", ALL_LABELS)
    assert (total.tp, total.fp, total.fn) == (3, 0, 0)
    assert total.f1 == 1.0
    assert report.leak_rate(ALL_LABELS) == 0.0
    assert report.errors == []


def test_wrong_border_is_partial_but_not_exact():
    first_name = Span(0, 5, "person", "Maria")
    report = score(GOLD, {"t1": [first_name, CPF, ADDR]})
    assert report.exact["person"].recall == 0.0
    assert report.exact["person"].fp == 1
    assert report.partial["person"].recall == 1.0
    assert report.leaked["person"] == 0  # o nome foi pelo menos tocado


def test_wrong_label_is_error_but_not_leak():
    as_cnh = Span(17, 31, "cnh", "529.982.247-25")
    report = score(GOLD, {"t1": [NAME, as_cnh, ADDR]})
    assert report.exact["cpf"].fn == 1
    assert report.exact["cnh"].fp == 1
    assert report.leaked["cpf"] == 0  # seria mascarado mesmo com rótulo errado


def test_missing_entity_leaks():
    report = score(GOLD, {"t1": [NAME, CPF]})
    assert report.leaked["address"] == 1
    assert report.leak_rate(ALL_LABELS) == pytest.approx(1 / 3)
    assert ("t1", "fn", ADDR) in report.errors


def test_text_without_prediction_counts_as_empty():
    report = score(GOLD, {})
    assert report.group("exact", ALL_LABELS).fn == 3
    assert report.leak_rate(ALL_LABELS) == 1.0


def test_false_positive_on_negative_text():
    negative = [Example("n1", "Pedido 123.456.789-00 enviado.", ())]
    report = score(negative, {"n1": [Span(7, 21, "cpf", "123.456.789-00")]})
    assert report.exact["cpf"].fp == 1
    assert report.exact["cpf"].precision == 0.0


def test_partial_match_uses_each_prediction_once():
    ana, bia = Span(0, 3, "person", "Ana"), Span(6, 9, "person", "Bia")
    two_names = Example("t2", "Ana e Bia", (ana, bia))
    one_big = Span(0, 9, "person", "Ana e Bia")
    report = score([two_names], {"t2": [one_big]})
    assert report.partial["person"].tp == 1
    assert report.partial["person"].fn == 1


def test_resolve_applies_threshold_and_keeps_highest_score():
    low = Span(17, 31, "cpf", "x", score=0.2)
    cpf = Span(17, 31, "cpf", "x", score=0.6)
    cnh = Span(17, 31, "cnh", "x", score=0.9)
    assert resolve([low], 0.5) == []
    assert resolve([cpf, cnh], 0.5) == [cnh]
    assert resolve([cpf, NAME], 0.5) == [NAME, cpf]  # sem sobreposição: ficam os dois, em ordem


def test_counts_without_data_are_zero():
    assert (Counts().precision, Counts().recall, Counts().f1) == (0.0, 0.0, 0.0)


def test_predictions_round_trip(tmp_path):
    path = tmp_path / "preds.jsonl"
    spans = [Span(0, 11, "person", "Maria Souza", 0.87654321)]
    write_predictions(path, {"t1": spans, "t2": []}, baseline="x", seconds=1.0)
    meta, back = read_predictions(path)
    assert meta == {"baseline": "x", "seconds": 1.0}
    assert back["t1"] == [Span(0, 11, "person", "Maria Souza", 0.8765)]
    assert back["t2"] == []


def test_load_gold_reads_test_format(tmp_path):
    entities = {label: [] for label in ALL_LABELS}
    entities["cpf"] = [{"text": CPF.text, "start": CPF.start, "end": CPF.end}]
    entities["person"] = [{"text": NAME.text, "start": NAME.start, "end": NAME.end}]
    record = {"input": TEXT, "output": {"entities": entities}, "meta": {"uid": "t1"}}
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    [example] = load_gold(path)
    assert example.uid == "t1"
    assert [s.label for s in example.spans] == ["person", "cpf"]


def test_load_gold_reads_validation_format_and_its_labels(tmp_path):
    """A validação sintética não tem `meta.uid` nem anota o `processo_cnj`."""
    entities = {label: [] for label in ALL_LABELS if label != "processo_cnj"}
    entities["person"] = [{"text": NAME.text, "start": NAME.start, "end": NAME.end}]
    path = tmp_path / "val.jsonl"
    lines = [json.dumps({"input": TEXT, "output": {"entities": entities}}, ensure_ascii=False)] * 2
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert [e.uid for e in load_gold(path)] == ["0", "1"]
    labels = annotated_labels(path)
    assert "processo_cnj" not in labels and len(labels) == len(ALL_LABELS) - 1


def test_descriptions_are_short_enough_for_gliner_v1():
    assert all(len(d.split()) <= 8 for d in DESCRIPTIONS.values())
    assert len(set(DESCRIPTIONS.values())) == len(DESCRIPTIONS)  # o v1 mapeia de volta pelo nome


def test_hybrid_takes_ids_from_regex_and_generics_from_model():
    regex = {"t1": [CPF, Span(41, 50, "phone", "Rua A, 10")]}  # regex não sabe de nomes
    model = {"t1": [NAME, Span(17, 31, "cnh", "x", 0.9), ADDR]}
    combined = resolve(hybrid(regex, model)["t1"], 0.5)
    assert combined == [NAME, CPF, ADDR]
    assert hybrid({}, {"t2": [NAME]}) == {"t2": [NAME]}


CNJ = Span(0, 25, "processo_cnj", "0000001-39.2024.8.26.0100")


def test_with_regex_only_keeps_model_and_takes_cnj_from_regex():
    regex = {"t1": [CPF, CNJ]}
    model = {"t1": [NAME, Span(17, 31, "cnh", "x", 0.9), Span(0, 5, "processo_cnj", "x", 0.9)]}
    combined = with_regex_only(regex, model)["t1"]
    assert CPF not in combined  # IDs continuam com o modelo, mesmo com o rótulo errado
    assert Span(17, 31, "cnh", "x", 0.9) in combined
    assert [s for s in combined if s.label == "processo_cnj"] == [CNJ]


def test_union_keeps_everything_and_regex_wins_overlaps():
    regex = {"t1": [CPF]}
    model = {"t1": [NAME, Span(17, 31, "cnh", "x", 0.9)], "t2": [ADDR]}
    combined = union(regex, model)
    assert resolve(combined["t1"], 0.5) == [NAME, CPF]
    assert combined["t2"] == [ADDR]
