"""Testes do preenchimento de placeholders e do formato de treino."""

import json

import pytest

from brgliner.labels import MODEL_LABELS
from brgliner.spans import Span
from brgliner_data.generators import ValueGenerator
from brgliner_data.placeholders import TemplateError, fill, placeholders_in
from brgliner_data.records import alignment_problems, to_record


@pytest.fixture
def generator():
    return ValueGenerator(seed=0, corrupt_rate=0.0)


def test_offsets_point_to_the_values(generator):
    filled = fill("Eu, {PERSON_1}, CPF {CPF_1}, residente na {ADDRESS_1}.", generator)
    assert [s.label for s in filled.spans] == ["person", "cpf", "address"]
    for span in filled.spans:
        assert filled.text[span.start : span.end] == span.text
    assert "{" not in filled.text


def test_same_placeholder_same_value_different_number_different_value(generator):
    filled = fill("{PERSON_1} e {PERSON_2}. Assina: {PERSON_1}.", generator)
    first, second, again = filled.spans
    assert first.text == again.text
    assert first.text != second.text


def test_multiword_labels(generator):
    filled = fill("título {TITULO_ELEITOR_1}, pix {CHAVE_PIX_1}", generator)
    assert [s.label for s in filled.spans] == ["titulo_eleitor", "chave_pix"]


def test_corrupted_values_are_reported():
    filled = fill("CPF {CPF_1}", ValueGenerator(seed=0, corrupt_rate=1.0))
    assert filled.corrupted == filled.spans


@pytest.mark.parametrize("template", ["Nome: {NOME_1}", "CPF {CPF}", "CPF {cpf_1}"])
def test_bad_placeholders(generator, template):
    with pytest.raises(TemplateError):
        fill(template, generator)


def test_placeholders_in():
    assert placeholders_in("{CPF_1} {PERSON_1} {CPF_2}") == ["cpf", "person"]


def test_glued_value_is_not_aligned(generator):
    """O LLM às vezes escreve "CPF{CPF_1}": o número vira parte de outra palavra."""
    filled = fill("CPF{CPF_1}", generator)
    assert alignment_problems(filled.text, filled.spans)


def test_record_format(generator):
    filled = fill("Eu, {PERSON_1}, CPF {CPF_1}.", generator)
    record = to_record(filled.text, filled.spans)
    entities = record["output"]["entities"]
    assert record["input"] == filled.text
    assert list(entities) == list(MODEL_LABELS)  # todos os rótulos, mesmo vazios
    assert entities["cnh"] == []
    person = entities["person"][0]
    assert filled.text[person["start"] : person["end"]] == person["text"]
    json.dumps(record, ensure_ascii=False)  # serializável


def test_regex_only_labels_stay_out_of_the_record():
    span = Span(9, 34, "processo_cnj", "0000001-39.2024.8.26.0100")
    entities = to_record("processo 0000001-39.2024.8.26.0100", [span])["output"]["entities"]
    assert "processo_cnj" not in entities


def test_gliner2_accepts_our_records(tmp_path, generator):
    """A própria biblioteca de treino valida o arquivo (texto e offsets conferem)."""
    from gliner2.training.data import TrainingDataset

    path = tmp_path / "train.jsonl"
    with path.open("w") as f:
        for _ in range(20):
            filled = fill("Eu, {PERSON_1}, CPF {CPF_1}, tel. {PHONE_1}, {EMAIL_1}.", generator)
            f.write(json.dumps(to_record(filled.text, filled.spans), ensure_ascii=False) + "\n")
    report = TrainingDataset.load(str(path)).validate()
    assert report["invalid"] == 0
