"""Templates, LeNER-Br, filtro de nomes e montagem do dataset (sem LLM, sem GPU, sem rede)."""

import json
import random

import pytest

from brgliner.labels import MODEL_LABELS
from brgliner.spans import Span
from brgliner_data import llm, templates
from brgliner_data.corpora import lener
from brgliner_data.dataset import Builder, Config, spread_date_years
from brgliner_data.generators import ValueGenerator
from brgliner_data.name_filter import unlabeled
from brgliner_data.negatives import NEGATIVES
from brgliner_data.placeholders import fill, gender_hint
from brgliner_data.records import alignment_problems


@pytest.fixture
def generator():
    return ValueGenerator(seed=0)


# --- templates -----------------------------------------------------------------------------------


def test_inflect():
    assert templates.inflect("brasileir[o|a], portador[|a]", "m") == "brasileiro, portador"
    assert templates.inflect("brasileir[o|a], portador[|a]", "f") == "brasileira, portadora"


@pytest.mark.parametrize("make", [templates.positive_template, templates.negative_template])
def test_templates_fill_and_align(make, generator):
    rng = random.Random(0)
    for _ in range(500):
        t = make(rng)
        assert "[" not in t.text or "|" not in t.text  # nenhuma flexão sobrando
        filled = fill(t.text, generator, genders=t.genders)
        spans = [s for s in filled.spans if s.label in MODEL_LABELS]
        assert alignment_problems(filled.text, spans) == []
        if make is templates.negative_template:
            assert filled.spans == []


def test_qualification_gender_agrees_with_name(generator):
    rng = random.Random(1)
    for _ in range(50):
        t = templates.qualification(rng)
        word = "brasileira" if t.genders["PERSON_1"] == "f" else "brasileiro"
        assert word in t.text


def test_template_negative_fields_match_negatives():
    assert set(templates.NEGATIVE_FIELD_NAMES) == set(NEGATIVES)


# --- LLM: prompts --------------------------------------------------------------------------------


def test_build_prompt_uses_given_labels():
    prompt, labels = llm.build_prompt(llm.GENRES[0], random.Random(0), ["cpf", "cnh"])
    assert labels == ["cpf", "cnh"]
    assert "{CPF_1}" in prompt and "{CNH_1}" in prompt


def test_negative_prompt_asks_for_no_personal_data():
    prompt, names = llm.build_negative_prompt(llm.NEGATIVE_GENRES[0], random.Random(0))
    assert "NÃO tem nenhum dado pessoal" in prompt
    assert all(f"{{{name.upper()}_1}}" in prompt for name in names)


# --- gênero e filtro de nomes --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "expected"),
    [("falando da", "f"), ("a eminente", "f"), ("RELATORA: MINISTRA", "f"), ("o apelante", "m"),
     ("Presentes os Ministros", None), ("", None)],
)  # fmt: skip
def test_gender_hint(before, expected):
    assert gender_hint(before) == expected


def test_unlabeled_names():
    text = "O João mora na Rua Castro Alves, 42, e a atendente confirmou."
    detected = [
        {"text": "João", "start": 2, "end": 6},
        {"text": "Castro Alves", "start": 19, "end": 31},
        {"text": "atendente", "start": 41, "end": 50},
        {"text": "OG025155729BR", "start": 0, "end": 1},
    ]
    address = Span(15, 35, "address", text[15:35])
    assert unlabeled(detected, [address]) == ["João"]


# --- LeNER-Br ---


def _sentence(raw: str) -> lener.Sentence:
    return [tuple(pair.split("/")) for pair in raw.split()]


def test_lener_people_become_placeholders():
    sentence = _sentence(
        "O/O réu/O João/B-PESSOA Silva/I-PESSOA ,/O residente/O em/O Taubaté/B-LOCAL ,/O "
        "pagou/O a/O Maria/B-PESSOA ,/O e/O João/B-PESSOA Silva/I-PESSOA recorreu/O ./O"
    )
    t = lener.to_template(sentence, random.Random(0))
    assert t is not None
    assert "João" not in t.text and "Maria" not in t.text and "Taubaté" not in t.text
    assert t.text.count("{PERSON_1}") == 2 and "{PERSON_2}" in t.text  # mesmo nome, mesmo k
    assert " ," not in t.text and " ." not in t.text


def test_lener_drops_sentences_with_other_document_numbers():
    sentence = _sentence(
        "O/O CPF/O do/O réu/O é/O 529.982.247-25/O ,/O conforme/O os/O autos/O ./O"
    )
    assert lener.to_template(sentence, random.Random(0)) is None


# --- montagem ------------------------------------------------------------------------------------


def test_builder_is_deterministic_and_resumes(tmp_path):
    def build(out, train):
        config = Config(out, train=train, val=2, sources=("template", "template_negativo"))
        Builder(config, log=lambda _: None).run()
        return [json.loads(line) for line in (out / "cache" / "template.jsonl").open()]

    full = build(tmp_path / "a", train=40)
    build(tmp_path / "b", train=10)  # interrompido "no meio"…
    resumed = build(tmp_path / "b", train=40)  # …e retomado
    assert resumed == full

    stats = json.loads((tmp_path / "a" / "stats.json").read_text())
    assert stats["exemplos"]["val"] + stats["exemplos"]["train"] == sum(
        Config(tmp_path, train=40, val=2).targets[s] for s in ("template", "template_negativo")
    )
    for split in ("train", "val"):
        for line in (tmp_path / "a" / f"{split}.jsonl").open():
            record = json.loads(line)
            assert set(record["output"]["entities"]) == set(MODEL_LABELS)


def test_lener_injected_documents_always_fill(generator):
    sentence = _sentence("O/O réu/O João/B-PESSOA Silva/I-PESSOA recorreu/O da/O decisão/O "
                         "proferida/O pelo/O juízo/O ./O")  # fmt: skip
    for seed in range(300):
        t = lener.to_template(sentence, random.Random(seed))
        assert t is not None
        fill(t.text, generator, genders=t.genders)  # não pode sobrar {UF} nem outro placeholder


def test_spread_date_years_only_touches_years_outside_entities():
    text = "Nasceu em 10/03/1961. Vistoria em 20/05/2023 e reunião em 3 de maio de 2024."
    birth = {"text": "10/03/1961", "start": 10, "end": 20}
    record = {"input": text, "output": {"entities": {"birth_date": [birth], "cpf": []}}}
    spread_any = False
    for seed in range(20):
        new, changed = spread_date_years(record, random.Random(seed))
        assert len(new["input"]) == len(text)  # posições dos spans continuam valendo
        assert new["input"][10:20] == "10/03/1961"  # o nascimento não muda
        assert new["output"] == record["output"]
        kept = [new["input"][i] == c for i, c in enumerate(text)]
        changed_at = [i for i, same in enumerate(kept) if not same]
        assert all(text[i].isdigit() for i in changed_at)  # só dígitos do ano mudam
        spread_any |= changed > 0
    assert spread_any
    assert record["input"] == text  # o original não é alterado


def test_spread_date_years_skips_feb_29():
    record = {"input": "Evento em 29/02/2024.", "output": {"entities": {}}}
    for seed in range(10):
        assert spread_date_years(record, random.Random(seed))[1] == 0
