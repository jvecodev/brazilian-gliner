"""Testes dos dígitos verificadores.

Os vetores válidos foram conferidos com uma implementação independente (validate-docbr). São
números sintéticos, não documentos de pessoas reais.
"""

import random

import pytest

from brgliner.validators import (
    VALIDATORS,
    checksum_valid,
    cnh,
    cnpj,
    cns,
    cpf,
    pis,
    processo_cnj,
    renavam,
    titulo_eleitor,
)

VALID = [
    ("cpf", "123.456.789-09"),
    ("cpf", "12345678909"),
    ("cpf", "123 456 789 09"),
    ("cnpj", "11.222.333/0001-81"),
    ("cnpj", "11222333000181"),
    ("cnpj", "12.ABC.345/01DE-35"),  # exemplo oficial do CNPJ alfanumérico
    ("cnpj", "12abc34501de35"),  # minúsculas são aceitas
    ("cnh", "12345678900"),
    ("pis", "123.45678.90-0"),
    ("renavam", "01234567897"),
    ("titulo_eleitor", "1234 5678 0191"),
    ("cns", "123 4567 8901 0000"),  # definitivo, final 000
    ("cns", "100000000060018"),  # definitivo, final 001
    ("cns", "700000000000005"),  # provisório
    ("processo_cnj", "0000001-39.2024.8.26.0100"),
]

INVALID = [
    ("cpf", "123.456.789-00"),  # DV errado
    ("cpf", "111.111.111-11"),  # fecha a conta, mas dígitos repetidos não são emitidos
    ("cpf", "1234567890"),  # 10 dígitos
    ("cpf", "abc12345678909"),  # lixo junto
    ("cnpj", "11.222.333/0001-80"),
    ("cnpj", "00000000000000"),
    ("cnpj", "12.ABC.345/01DE-3A"),  # DV com letra
    ("cnh", "12345678901"),
    ("pis", "123.45678.90-1"),
    ("renavam", "01234567890"),
    ("titulo_eleitor", "1234 5678 0192"),
    ("titulo_eleitor", "1234 5678 2991"),  # UF 29 não existe
    ("cns", "123 4567 8901 0001"),
    ("cns", "323 4567 8901 0000"),  # começa com 3
    ("processo_cnj", "0000001-38.2024.8.26.0100"),
]


@pytest.mark.parametrize(("label", "value"), VALID)
def test_valid(label, value):
    assert VALIDATORS[label](value)


@pytest.mark.parametrize(("label", "value"), INVALID)
def test_invalid(label, value):
    assert not VALIDATORS[label](value)


def test_checksum_valid_is_none_for_labels_without_dv():
    assert checksum_valid("placa", "ABC1D23") is None
    assert checksum_valid("cpf", "123.456.789-09") is True


def test_same_number_can_pass_more_than_one_dv():
    """Por isso a regex devolve *candidatos* e o contexto decide (decisão 23 do README)."""
    assert cnh.is_valid("12345678900")
    assert pis.is_valid("12345678900")
    assert renavam.is_valid("12345678900")
    assert not cpf.is_valid("12345678900")


# Ida e volta: um número montado com check_digits sempre passa no is_valid.
_rng = random.Random(42)
_DIGITS = "0123456789"


def _rand(n: int, alphabet: str = _DIGITS) -> str:
    return "".join(_rng.choice(alphabet) for _ in range(n))


ROUND_TRIP = [
    *[(cpf, b) for b in (_rand(9) for _ in range(50))],
    *[(cnpj, b) for b in (_rand(12, _DIGITS + "ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(50))],
    *[(cnh, b) for b in (_rand(9) for _ in range(50))],
    *[(pis, b) for b in (_rand(10) for _ in range(50))],
    *[(renavam, b) for b in (_rand(10) for _ in range(50))],
    *[(titulo_eleitor, _rand(8) + f"{_rng.randint(1, 28):02d}") for _ in range(50)],
    *[(cns, _rng.choice("12") + _rand(10)) for _ in range(50)],
]


@pytest.mark.parametrize(("module", "base"), ROUND_TRIP)
def test_check_digits_round_trip(module, base):
    full = base + module.check_digits(base)
    if len(set(full)) == 1:  # base repetida: "111111111" + "11" é rejeitado de propósito
        pytest.skip("dígitos repetidos")
    assert module.is_valid(full)


def test_processo_cnj_round_trip():
    # A base segue a ordem do cálculo (N A J TR O); o DD vai para a posição 8–9 da máscara.
    for _ in range(50):
        sequential, rest = _rand(7), _rand(11)
        dd = processo_cnj.check_digits(sequential + rest)
        assert processo_cnj.is_valid(sequential + dd + rest)


@pytest.mark.parametrize(
    ("module", "bad_base"),
    [(cpf, "12345678"), (cnpj, "12.ABC.345/01"), (cnh, "1234567890"), (cns, "32345678901")],
)
def test_check_digits_rejects_bad_base(module, bad_base):
    with pytest.raises(ValueError):
        module.check_digits(bad_base)
