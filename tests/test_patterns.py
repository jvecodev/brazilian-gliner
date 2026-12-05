"""Testes da camada de regex (candidatos) e do baseline só-regex (rótulo final)."""

import pytest

from brgliner.patterns import find_candidates
from brgliner.regex_only import detect


def _labels_at(text: str, value: str) -> dict:
    """Rótulos candidatos do trecho `value` dentro de `text`."""
    start = text.index(value)
    for c in find_candidates(text):
        if (c.start, c.end) == (start, start + len(value)):
            return c.labels
    raise AssertionError(f"{value!r} não virou candidato: {find_candidates(text)}")


def _detected(text: str) -> list[tuple[str, str]]:
    return [(s.label, s.text) for s in detect(text)]


# --- Candidatos ----------------------------------------------------------------------------------


def test_bare_11_digits_are_candidates_for_four_labels_with_their_dv():
    labels = _labels_at("número 12345678900", "12345678900")
    assert labels == {"cpf": False, "cnh": True, "pis": True, "renavam": True}


def test_mask_narrows_the_candidates():
    assert _labels_at("x 123.456.789-09 x", "123.456.789-09") == {"cpf": True}
    assert _labels_at("x 123.45678.90-0 x", "123.45678.90-0") == {"pis": True}


def test_invalid_dv_is_still_a_candidate():
    """O DV errado não some: a fusão precisa das bordas quando o modelo diz "cpf"."""
    assert _labels_at("meu CPF é 123.456.789-00", "123.456.789-00") == {"cpf": False}


@pytest.mark.parametrize(
    "text",
    [
        "1.123.456.789-09",  # número maior
        "12345678909876",  # 14 dígitos: CNPJ, não CPF
        "R$ 123.456.789,09",  # valor em reais
    ],
)
def test_no_cpf_inside_longer_numbers(text):
    assert all("cpf" not in c.labels for c in find_candidates(text))


def test_alphanumeric_cnpj_without_mask_needs_valid_dv():
    assert find_candidates("CONSTITUICAO88") == []
    assert _labels_at("cnpj 12ABC34501DE35", "12ABC34501DE35") == {"cnpj": True}


def test_keyword_anchored_value_has_tight_borders():
    """Em "CEP: 01310100" o span é só o número, sem a palavra-chave."""
    assert _labels_at("CEP: 01310100", "01310100") == {"cep": None}
    assert _labels_at("RG nº 1234567 SSP/SP", "1234567") == {"rg": None}


# --- Baseline só-regex ---------------------------------------------------------------------------


# Os casos da tabela "Fusão" do README, vistos só pela regex.
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Maria, cpf 12345678909", [("cpf", "12345678909")]),
        ("CNH nº 12345678900", [("cnh", "12345678900")]),  # palavra-chave desempata
        ("meu CPF é 123.456.789-00", [("cpf", "123.456.789-00")]),
        ("Pedido 123.456.789-09", [("cpf", "123.456.789-09")]),  # falso positivo aceito
        ("Rua Augusta, 1500", []),  # endereço é com o modelo
    ],
)
def test_readme_fusion_cases(text, expected):
    assert _detected(text) == expected


def test_full_sentence():
    text = (
        "Eu, Maria Souza, CPF 123.456.789-09, RG 12.345.678-9, CNH 04512345678, CEP 01310-100. "
        "Contato: (11) 91234-5678, maria@exemplo.com.br."
    )
    assert _detected(text) == [
        ("cpf", "123.456.789-09"),
        ("rg", "12.345.678-9"),
        ("cnh", "04512345678"),  # DV inválido, mas a palavra-chave "CNH" garante o rótulo
        ("cep", "01310-100"),
        ("phone", "(11) 91234-5678"),
        ("email", "maria@exemplo.com.br"),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("CNPJ 12.ABC.345/01DE-35", ("cnpj", "12.ABC.345/01DE-35")),
        ("Processo 0000001-39.2024.8.26.0100", ("processo_cnj", "0000001-39.2024.8.26.0100")),
        ("título de eleitor 1234 5678 0191", ("titulo_eleitor", "1234 5678 0191")),
        ("cartão SUS 123 4567 8901 0000", ("cns", "123 4567 8901 0000")),
        ("RENAVAM 01234567897", ("renavam", "01234567897")),
        ("placa ABC1D23", ("placa", "ABC1D23")),
        ("placa antiga ABC-1234", ("placa", "ABC-1234")),
        ("advogada inscrita na OAB/SP 123.456", ("oab", "OAB/SP 123.456")),
        ("whats +55 11 91234-5678", ("phone", "+55 11 91234-5678")),
        ("tel 11912345678", ("phone", "11912345678")),  # palavra-chave vence os DVs
        (
            "pix 123e4567-e89b-12d3-a456-426614174000",
            ("chave_pix", "123e4567-e89b-12d3-a456-426614174000"),
        ),
        ("dados: ag. 1234 c/c 56789-0", ("conta_bancaria", "ag. 1234 c/c 56789-0")),
    ],
)
def test_single_entity(text, expected):
    assert _detected(text) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "valor de R$ 12.345.678,90",
        "entre 2020-2024",
        "art. 5º, inciso X, da CONSTITUICAO88",
        "número 12345678901",  # 11 dígitos sem nenhum DV válido e sem palavra-chave
    ],
)
def test_hard_negatives(text):
    assert detect(text) == []


def test_closest_keyword_wins():
    text = "CPF 123.456.789-09 e CNH 12345678900"
    assert _detected(text) == [("cpf", "123.456.789-09"), ("cnh", "12345678900")]


def test_spans_point_into_the_text():
    text = "Contato: maria@exemplo.com.br, CPF 123.456.789-09."
    for span in detect(text):
        assert text[span.start : span.end] == span.text
