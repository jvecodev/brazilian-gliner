"""RENAVAM: 10 dígitos-base + 1 DV (módulo 11). Números antigos de 9 dígitos são completados
com zeros à esquerda até 11.

Pesos 3, 2, 9, 8, 7, 6, 5, 4, 3, 2 (os mesmos do PIS).
"""

from __future__ import annotations

from ._common import digits_of, mod11, weighted_sum

LENGTH = 11
_WEIGHTS = (3, 2, 9, 8, 7, 6, 5, 4, 3, 2)


def check_digits(base: str) -> str:
    """Calcula o DV a partir dos 10 dígitos-base."""
    digits = digits_of(base, LENGTH - 1)
    if digits is None:
        raise ValueError(f"a base do RENAVAM tem 10 dígitos: {base!r}")
    return str(mod11(weighted_sum(digits, _WEIGHTS)))


def is_valid(value: str) -> bool:
    """True se `value` (11 dígitos, com ou sem hífen antes do DV) tiver DV correto."""
    digits = digits_of(value, LENGTH)
    if digits is None:
        return False
    base = "".join(map(str, digits[:10]))
    return check_digits(base) == str(digits[10])
