"""Número único de processo judicial (Res. CNJ nº 65/2008): NNNNNNN-DD.AAAA.J.TR.OOOO.

- NNNNNNN: número sequencial;  DD: dígitos verificadores;  AAAA: ano de ajuizamento;
- J: segmento da Justiça;  TR: tribunal;  OOOO: unidade de origem.

O DV usa o "módulo 97" (ISO 7064), o mesmo do IBAN: juntando tudo na ordem N A J TR O DD, o
número de 20 dígitos tem que deixar resto 1 na divisão por 97.
"""

from __future__ import annotations

from ._common import digits_of

LENGTH = 20


def _reorder(digits: str) -> str:
    """Máscara NNNNNNN DD AAAA J TR OOOO → ordem do cálculo N A J TR O (sem o DD)."""
    return digits[:7] + digits[9:]


def check_digits(base: str) -> str:
    """Calcula o DD a partir dos 18 dígitos restantes, na ordem N(7) A(4) J(1) TR(2) O(4)."""
    digits = digits_of(base, LENGTH - 2)
    if digits is None:
        raise ValueError(f"a base do processo tem 18 dígitos: {base!r}")
    number = int("".join(map(str, digits)) + "00")
    return f"{98 - number % 97:02d}"


def is_valid(value: str) -> bool:
    """True se `value` (com ou sem máscara) tiver o DD correto."""
    digits = digits_of(value, LENGTH)
    if digits is None:
        return False
    clean = "".join(map(str, digits))
    return check_digits(_reorder(clean)) == clean[7:9]
