"""Peças compartilhadas pelos validadores: limpeza da entrada e o "módulo 11" da Receita."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Separadores que aparecem nas máscaras: 123.456.789-09, 12.345.678/0001-95, 1234 5678 9012…
_SEPARATORS = re.compile(r"[\s./-]")
_ASCII_DIGITS = re.compile(r"[0-9]+")


def strip_separators(value: str) -> str:
    """Remove pontos, barras, hífens e espaços: '123.456.789-09' → '12345678909'."""
    return _SEPARATORS.sub("", value)


def digits_of(value: str, length: int) -> list[int] | None:
    """Devolve os dígitos de `value` sem a máscara, ou None se não sobrarem `length` dígitos.

    Qualquer outro caractere (letra, vírgula…) invalida a entrada: 'abc12345678909' não é CPF.
    """
    clean = strip_separators(value)
    if len(clean) != length or not _ASCII_DIGITS.fullmatch(clean):
        return None
    return [int(c) for c in clean]


def weighted_sum(values: Sequence[int], weights: Sequence[int]) -> int:
    """Σ valor × peso. `strict=True` pega erro de tamanho (pesos a mais ou a menos)."""
    return sum(v * w for v, w in zip(values, weights, strict=True))


def mod11(total: int) -> int:
    """DV pelo "módulo 11" usado em CPF, CNPJ, PIS e RENAVAM.

    resto = total % 11; se o resto for 0 ou 1 o DV é 0, senão é 11 − resto.
    """
    remainder = total % 11
    return 0 if remainder < 2 else 11 - remainder


def all_same(chars: Sequence[object]) -> bool:
    """'11111111111' passa na conta do DV, mas a Receita não emite: tratamos como inválido."""
    return len(set(chars)) == 1
