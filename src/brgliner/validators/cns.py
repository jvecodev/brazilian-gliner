"""CNS, o Cartão Nacional de Saúde (SUS): 15 dígitos.

Exemplo de máscara: 123 4567 8901 2345.

Existem dois tipos, identificados pelo 1º dígito:
- 1 ou 2 (definitivo): 11 dígitos-base + "000" ou "001" + 1 DV;
- 7, 8 ou 9 (provisório): sem estrutura interna.

Regra de validação: Σ dígito × peso, com pesos 15, 14, …, 1, tem que ser múltiplo de 11. O
definitivo ainda precisa ter exatamente o final que `check_digits` gera a partir da base. (O "001"
existe para ajustar a soma quando o DV daria 10.)
"""

from __future__ import annotations

from ._common import digits_of, weighted_sum

LENGTH = 15
_WEIGHTS = range(15, 0, -1)
_FIRST_DIGITS = {1, 2, 7, 8, 9}


def check_digits(base: str) -> str:
    """Completa um CNS definitivo: a partir dos 11 dígitos-base (que começam com 1 ou 2),
    devolve os 4 dígitos finais ('000' ou '001' + DV)."""
    digits = digits_of(base, 11)
    if digits is None or digits[0] not in (1, 2):
        raise ValueError(f"a base do CNS definitivo tem 11 dígitos e começa com 1 ou 2: {base!r}")
    total = weighted_sum(digits, range(15, 4, -1))
    dv = (11 - total % 11) % 11
    if dv == 10:
        # "001" soma 1 × peso 2 = 2 à conta, e o novo DV sempre cabe num dígito.
        return f"001{(11 - (total + 2) % 11) % 11}"
    return f"000{dv}"


def is_valid(value: str) -> bool:
    """True se `value` (com ou sem espaços) for um CNS definitivo ou provisório válido."""
    digits = digits_of(value, LENGTH)
    if digits is None or digits[0] not in _FIRST_DIGITS:
        return False
    if digits[0] in (1, 2):
        clean = "".join(map(str, digits))
        return check_digits(clean[:11]) == clean[11:]
    return weighted_sum(digits, _WEIGHTS) % 11 == 0
