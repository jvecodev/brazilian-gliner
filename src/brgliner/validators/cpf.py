"""CPF: 9 dígitos-base + 2 DVs (módulo 11).

Exemplo: 123.456.789-09
- 1º DV: pesos 10, 9, …, 2 sobre os 9 dígitos-base.
- 2º DV: pesos 11, 10, …, 2 sobre os 9 dígitos-base + o 1º DV.
"""

from __future__ import annotations

from ._common import all_same, digits_of, mod11, weighted_sum

LENGTH = 11


def check_digits(base: str) -> str:
    """Calcula os 2 DVs a partir dos 9 dígitos-base: '123456789' → '09'."""
    digits = digits_of(base, LENGTH - 2)
    if digits is None:
        raise ValueError(f"a base do CPF tem 9 dígitos: {base!r}")
    d1 = mod11(weighted_sum(digits, range(10, 1, -1)))
    d2 = mod11(weighted_sum([*digits, d1], range(11, 1, -1)))
    return f"{d1}{d2}"


def is_valid(value: str) -> bool:
    """True se `value` (com ou sem máscara) for um CPF com DVs corretos."""
    digits = digits_of(value, LENGTH)
    if digits is None or all_same(digits):
        return False
    base = "".join(map(str, digits[:9]))
    return check_digits(base) == f"{digits[9]}{digits[10]}"
