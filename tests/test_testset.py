"""Conjunto de teste e ida e volta com o Label Studio (sem LLM, sem GPU)."""

import json
import xml.etree.ElementTree as ET
from collections import Counter

import pytest

from brgliner.labels import ALL_LABELS
from brgliner.spans import Span
from brgliner_data import labelstudio as ls
from brgliner_data import llm, testsetw
from brgliner_data.labelstudio import Suggestion


def test_test_genres_differ_from_training():
    train = {g.name for g in llm.GENRES + llm.NEGATIVE_GENRES}
    test = {g.name for g in testsetw.TEST_GENRES + testsetw.TEST_NEGATIVE_GENRES}
    assert not train & test


def test_every_label_is_reachable():
    assert set().union(*(g.labels for g in testsetw.TEST_GENRES)) == set(ALL_LABELS)


def test_test_prompt_is_worded_differently():
    genre = testsetw.TEST_GENRES[0]
    prompt = testsetw.build_test_prompt(genre, ["person", "cpf"])
    assert "{PERSON_1}" in prompt and "{CPF_1}" in prompt
    train_prompt, _ = llm.build_prompt(llm.GENRES[0], __import__("random").Random(0))
    assert "Regras:" in train_prompt and "Regras:" not in prompt


@pytest.mark.parametrize("text", ["sem emoji", "oi 😅 tudo bem? 👍🏽 João"])
def test_utf16_offsets_round_trip(text):
    for i in range(len(text) + 1):
        assert ls.js_to_py(text, ls.py_to_js(text, i)) == i


def test_config_is_valid_xml_with_all_labels():
    root = ET.fromstring(ls.config_xml())
    assert {label.get("value") for label in root.iter("Label")} == set(ALL_LABELS)


def _export(task: dict, result: list[dict]) -> dict:
    """Simula o export do Label Studio: a revisão aceitou `result` como anotação."""
    return {"id": 1, "data": task["data"], "annotations": [{"result": result}]}


def test_task_round_trip_keeps_spans_with_emoji():
    text = "😅 oi, sou a Ana Souza, CPF 529.982.247-25"
    spans = [Span(12, 21, "person", "Ana Souza"), Span(27, 41, "cpf", "529.982.247-25")]
    task = ls.to_task("t-1", text, [Suggestion(s, "gerador") for s in spans], fonte="manual")
    result = task["predictions"][0]["result"]
    assert result[0]["value"]["start"] == 13  # o emoji vale 2 no JavaScript

    reviewed = ls.from_export(_export(task, result))
    assert reviewed.status == "ok" and reviewed.problems == []
    entities = reviewed.record["output"]["entities"]
    assert set(entities) == set(ALL_LABELS)  # o teste tem os 19, inclusive processo_cnj
    assert entities["person"] == [{"text": "Ana Souza", "start": 12, "end": 21}]
    assert reviewed.record["meta"]["fonte"] == "manual"


def test_discarded_and_unreviewed_tasks():
    task = ls.to_task("t-2", "texto qualquer", [])
    choice = {"type": "choices", "value": {"choices": [ls.DISCARD]}}
    assert ls.from_export(_export(task, [choice])).status == "descartado"
    assert ls.from_export({"data": task["data"], "annotations": []}).status == "sem revisão"


def test_review_problems_are_reported():
    text = "CPF 529.982.247-25 ok"
    task = ls.to_task("t-3", text, [])
    bad = {"type": "labels", "value": {"start": 3, "end": 18, "labels": ["cpf"]}}  # " 529…"
    assert any("espaço na ponta" in p for p in ls.from_export(_export(task, [bad])).problems)


def test_manual_file(tmp_path):
    path = tmp_path / "manual.txt"
    path.write_text(
        testsetw.MANUAL_HEADER + "oi, sou a {PERSON_1}, pedido {PEDIDO_1}\n---\n\n"
        "meu cpf é 529.982.247-25\n---\n{CPFF_1} quebrado\n",
        encoding="utf-8",
    )
    items = testsetw.manual_items(path)
    assert [item.ok for item in items] == [True, True, False]
    assert [label for _, _, label in items[0].spans] == ["person"]  # pedido não vira rótulo

    pre = testsetw.suggestions(items[1], {"person": []})
    assert [(s.span.label, s.origin) for s in pre] == [("cpf", "regex")]


def test_suggestions_prefer_generator_spans():
    item = testsetw.Item(
        "x", "qwen", "", True, text="Eu, Ana Souza, e o João", spans=[[4, 13, "person"]]
    )
    zero_shot = {
        "person": [
            {"text": "Ana", "start": 4, "end": 7, "confidence": 0.9},
            {"text": "João", "start": 19, "end": 23, "confidence": 0.6},
        ]
    }
    pre = testsetw.suggestions(item, zero_shot)
    assert [(s.span.text, s.origin) for s in pre] == [("Ana Souza", "gerador"), ("João", "modelo")]


def test_overlap_with_training(tmp_path):
    train = tmp_path / "train.jsonl"
    seen = "o cliente informou que o pagamento foi feito ontem pela manhã na agência"
    train.write_text(json.dumps({"input": seen}) + "\n")
    shingles = testsetw.train_shingles(train)
    assert testsetw.overlap(seen, shingles) == 1.0
    assert (
        testsetw.overlap("um texto totalmente novo que não tem nada a ver com nada", shingles) == 0
    )


def test_builder_with_fake_llm_covers_labels(tmp_path):
    def fake_llm(model, prompt, seed):
        markers = [line.split()[1] for line in prompt.splitlines() if line.startswith("* {")]
        filler = "segue o texto pedido, escrito só para o teste automático, sem nenhum valor real:"
        return llm.LLMOutput(f"{filler} " + ", ".join(f"dado {m}" for m in markers) + ".", 1, 1)

    builder = testsetw.TestBuilder(tmp_path, log=lambda _: None, generate=fake_llm)
    items = builder.generate("qwen", 120)
    assert len(items) == 120
    texts_per_label = Counter(label for item in items for label in {s[2] for s in item.spans})
    assert min(texts_per_label[label] for label in ALL_LABELS) >= 8  # todos os 19 aparecem

    again = testsetw.TestBuilder(tmp_path, log=lambda _: None, generate=fake_llm).generate(
        "qwen", 120
    )
    assert [i.text for i in again] == [i.text for i in items]  # veio do cache
