"""Testes do prompt, do resgate de placeholders e das checagens de qualidade (sem Ollama)."""

import random

import pytest

from brgliner_data.generators import ValueGenerator
from brgliner_data.llm import GENRES, build_prompt, clean, fill_non_sensitive
from brgliner_data.quality import missing_labels, template_problems


@pytest.fixture
def generator():
    return ValueGenerator(seed=0, corrupt_rate=0.0)


def test_prompt_lists_the_required_placeholders():
    prompt, labels = build_prompt(GENRES[0], random.Random(0))
    assert 2 <= len(labels) <= 5
    assert set(labels) <= set(GENRES[0].labels)
    for label in labels:
        assert f"{{{label.upper()}_1}}" in prompt


def test_clean_removes_thinking_and_fences():
    assert clean("<think>hmm</think>\n```text\nOlá {PERSON_1}\n```") == "Olá {PERSON_1}"


def test_fill_non_sensitive(generator):
    text = fill_non_sensitive("Em {DATA_ENTREGA}, R$ {PRECO}, em {CIDADE_1}. {PERSON_1}", generator)
    assert "{DATA_ENTREGA}" not in text and "{PRECO}" not in text and "{CIDADE_1}" not in text
    assert "R$ R$" not in text
    assert text.endswith("{PERSON_1}")  # nossos rótulos ficam para o fill()


def test_official_negative_placeholders_are_left_for_fill(generator):
    text = "Em {DATA_1}, R$ {VALOR_1}, pedido {PEDIDO_1}."
    assert fill_non_sensitive(text, generator) == text


@pytest.mark.parametrize("placeholder", ["{DATA_NASCIMENTO_1}", "{NOME_DA_MAE}", "{DOCUMENTO_1}"])
def test_sensitive_looking_placeholders_are_not_salvaged(generator, placeholder):
    assert fill_non_sensitive(f"x {placeholder} x", generator) == f"x {placeholder} x"


GOOD = (
    "Eu, {PERSON_1}, inscrito no CPF sob o nº {CPF_1}, residente na {ADDRESS_1}, declaro para os "
    "devidos fins que recebi de {PERSON_2} a quantia de R$ 1.500,00 referente ao aluguel de março."
)


def test_good_template_passes(generator):
    assert template_problems(GOOD, generator) == []


def test_missing_labels_is_only_a_warning(generator):
    assert missing_labels(GOOD, ["person", "cnh"]) == ["cnh"]
    assert template_problems(GOOD, generator) == []


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (GOOD.replace("{CPF_1}", "123.456.789-09"), "valor escrito por extenso"),
        (GOOD.replace("{CPF_1}", "{CPF}"), "malformado"),
        (GOOD + " Data: {DATE_1}.", "desconhecido"),
        (GOOD.replace("nº {CPF_1}", "nº{CPF_1}"), "fronteira de palavra"),
        ("Oi {PERSON_1}, tudo bem?", "palavras"),
    ],
)
def test_bad_templates(generator, template, expected):
    problems = template_problems(template, generator)
    assert any(expected in p for p in problems), problems


def test_long_processo_cnj_is_fine_because_it_is_regex_only(generator):
    template = GOOD + " Processo nº {PROCESSO_CNJ_1}."
    assert template_problems(template, generator) == []
