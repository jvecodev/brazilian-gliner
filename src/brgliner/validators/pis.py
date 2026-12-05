"""PIS / PASEP / NIT / NIS: 10 dígitos-base + 1 DV (módulo 11).

Exemplo de máscara: 123.45678.90-1. Pesos 3, 2, 9, 8, 7, 6, 5, 4, 3, 2.
"""

from __future__ import annotations

from ._common import all_same, digits_of, mod11, weighted_sum

LENGTH = 11
_WEIGHTS = (3, 2, 9, 8, 7, 6, 5, 4, 3, 2)


def check_digits(base: str) -> str:
    """Calcula o DV a partir dos 10 dígitos-base."""
    digits = digits_of(base, LENGTH - 1)
    if digits is None:
        raise ValueError(f"a base do PIS tem 10 dígitos: {base!r}")
    return str(mod11(weighted_sum(digits, _WEIGHTS)))


def is_valid(value: str) -> bool:
    """True se `value` (com ou sem máscara) for um PIS com DV correto."""
    digits = digits_of(value, LENGTH)
    if digits is None or all_same(digits):
        return False
    base = "".join(map(str, digits[:10]))
    return check_digits(base) == str(digits[10])
