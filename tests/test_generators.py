"""Testes dos geradores de valores sintéticos."""

import pytest

from brgliner.labels import ALL_LABELS, MODEL_LABELS
from brgliner.patterns import find_candidates
from brgliner.spans import Span
from brgliner.validators import VALIDATORS
from brgliner_data.generators import ValueGenerator
from brgliner_data.records import alignment_problems

N = 300


@pytest.fixture(scope="module")
def samples() -> dict[str, list]:
    generator = ValueGenerator(seed=123)
    return {label: [generator.generate(label) for _ in range(N)] for label in ALL_LABELS}


def test_same_seed_same_values():
    a, b = ValueGenerator(seed=5), ValueGenerator(seed=5)
    assert [a.generate("cpf").text for _ in range(20)] == [
        b.generate("cpf").text for _ in range(20)
    ]
    assert [a.generate("person").text for _ in range(20)] == [
        b.generate("person").text for _ in range(20)
    ]


def test_unknown_label():
    with pytest.raises(KeyError):
        ValueGenerator().generate("passaporte")


@pytest.mark.parametrize("label", sorted(VALIDATORS))
def test_dv_matches_the_corrupted_flag(samples, label):
    """Valor normal tem DV válido; valor corrompido tem DV inválido. Sem exceção."""
    for value in samples[label]:
        assert VALIDATORS[label](value.text) is not value.corrupted, value


@pytest.mark.parametrize("label", sorted(VALIDATORS))
def test_about_ten_percent_corrupted(samples, label):
    rate = sum(v.corrupted for v in samples[label]) / N
    assert 0.04 < rate < 0.18


@pytest.mark.parametrize("label", [la for la in ALL_LABELS if la not in VALIDATORS])
def test_labels_without_dv_are_never_corrupted(samples, label):
    assert not any(v.corrupted for v in samples[label])


@pytest.mark.parametrize("label", MODEL_LABELS)
def test_every_value_is_visible_to_the_model(samples, label):
    """No meio de uma frase, o valor cai em fronteira de palavra e tem até 8 palavras."""
    for value in samples[label]:
        text = f"o valor {value.text} aqui"
        span = Span(8, 8 + len(value.text), label, value.text)
        assert alignment_problems(text, [span]) == []


# Rótulos cujos formatos gerados a regex inteira cobre (sem precisar de palavra-chave).
REGEX_COVERED = ["cpf", "cnpj", "cnh", "pis", "titulo_eleitor", "cns", "processo_cnj", "renavam",
                 "placa", "oab", "email"]  # fmt: skip


@pytest.mark.parametrize("label", REGEX_COVERED)
def test_regex_finds_every_valid_generated_value(samples, label):
    """Os formatos que o gerador produz são os mesmos que a camada de regex reconhece."""
    for value in samples[label]:
        if value.corrupted:  # "apaga" muda o tamanho, e aí o formato pode não casar mais
            continue
        text = f"o valor {value.text} aqui"
        spans = {(c.start, c.end): c.labels for c in find_candidates(text)}
        assert label in spans.get((8, 8 + len(value.text)), {}), value.text


def test_formats_vary(samples):
    cpfs = [v.text for v in samples["cpf"] if not v.corrupted]
    assert any("." in c for c in cpfs)
    assert any(c.isdigit() for c in cpfs)
    assert any(" " in c for c in cpfs)
    assert any(
        c[2] == "." and any(ch.isalpha() for ch in c) for c in (v.text for v in samples["cnpj"])
    )


def test_person_names_look_real(samples):
    """Sem palavra repetida ("Rocha da Rocha") e no máximo 2 prenomes antes dos sobrenomes."""
    particles = {"da", "de", "do", "das", "dos"}
    for value in samples["person"]:
        words = value.text.lower().split()
        cores = [w for w in words if w not in particles]
        assert len(cores) == len(set(cores)), value.text
        assert len(words) <= 7, value.text
