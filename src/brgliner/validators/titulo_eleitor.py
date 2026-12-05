"""Título de eleitor: 8 dígitos sequenciais + 2 da UF + 2 DVs (Res. TSE nº 23.659/2021, art. 36).

Exemplo de máscara: 1234 5678 0191.
- UF: 01 (SP) … 28 (exterior, "ZZ").
- 1º DV: pesos 2, 3, …, 9 sobre os 8 sequenciais; DV = soma % 11, e 10 vira 0.
- 2º DV: pesos 7, 8, 9 sobre os 2 da UF + o 1º DV; mesma regra.

Atenção: o DV é o próprio resto (e não 11 − resto, como no CPF). Algumas implementações aplicam
uma exceção para SP e MG (resto 0 vira 1) que não está na resolução; seguimos a resolução.
"""

from __future__ import annotations

from ._common import digits_of, weighted_sum

LENGTH = 12
_UF_CODES = range(1, 29)


def _dv(total: int) -> int:
    remainder = total % 11
    return 0 if remainder == 10 else remainder


def check_digits(base: str) -> str:
    """Calcula os 2 DVs a partir dos 10 dígitos-base (8 sequenciais + 2 da UF)."""
    digits = digits_of(base, LENGTH - 2)
    if digits is None:
        raise ValueError(f"a base do título tem 10 dígitos: {base!r}")
    d1 = _dv(weighted_sum(digits[:8], range(2, 10)))
    d2 = _dv(weighted_sum([*digits[8:10], d1], (7, 8, 9)))
    return f"{d1}{d2}"


def is_valid(value: str) -> bool:
    """True se `value` (com ou sem espaços) tiver UF entre 01 e 28 e DVs corretos."""
    digits = digits_of(value, LENGTH)
    if digits is None or digits[8] * 10 + digits[9] not in _UF_CODES:
        return False
    base = "".join(map(str, digits[:10]))
    return check_digits(base) == f"{digits[10]}{digits[11]}"
