"""CNPJ: 12 caracteres-base + 2 DVs (módulo 11), incluindo o CNPJ alfanumérico.

Exemplos: 11.222.333/0001-81 (numérico) e 12.ABC.345/01DE-35 (alfanumérico).

Desde a IN RFB nº 2.229/2024, os 12 primeiros caracteres podem ter letras maiúsculas; os 2 DVs
continuam numéricos. O cálculo é o mesmo de sempre, só que cada caractere vale o seu código ASCII
menos 48: '0'…'9' continuam valendo 0…9, 'A' vale 17, 'B' vale 18… 'Z' vale 42.
- 1º DV: pesos 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2.
- 2º DV: pesos 6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2 (inclui o 1º DV).
"""

from __future__ import annotations

import re

from ._common import all_same, mod11, strip_separators, weighted_sum

LENGTH = 14
_WEIGHTS_1 = (5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)
_WEIGHTS_2 = (6, *_WEIGHTS_1)
_BASE = re.compile(r"[0-9A-Z]{12}")
_FULL = re.compile(r"[0-9A-Z]{12}[0-9]{2}")


def _value(char: str) -> int:
    return ord(char) - 48


def check_digits(base: str) -> str:
    """Calcula os 2 DVs a partir dos 12 caracteres-base: '112223330001' → '81'."""
    clean = strip_separators(base).upper()
    if not _BASE.fullmatch(clean):
        raise ValueError(f"a base do CNPJ tem 12 caracteres (0-9, A-Z): {base!r}")
    values = [_value(c) for c in clean]
    d1 = mod11(weighted_sum(values, _WEIGHTS_1))
    d2 = mod11(weighted_sum([*values, d1], _WEIGHTS_2))
    return f"{d1}{d2}"


def is_valid(value: str) -> bool:
    """True se `value` (com ou sem máscara, numérico ou alfanumérico) tiver DVs corretos."""
    clean = strip_separators(value).upper()
    if not _FULL.fullmatch(clean) or all_same(clean):
        return False
    return check_digits(clean[:12]) == clean[12:]
