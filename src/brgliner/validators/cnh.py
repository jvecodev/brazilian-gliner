"""CNH (número de registro): 9 dígitos-base + 2 DVs.

O CONTRAN só diz que o número tem "9 caracteres mais 2 dígitos verificadores"; a conta abaixo é o
algoritmo usado pela comunidade (o mesmo da biblioteca validate-docbr), sem especificação oficial
pública. Para o projeto basta ser consistente: geradores e validador usam a mesma regra.

- 1º DV: pesos 9, 8, …, 1; DV = soma % 11, e se der 10 vira 0 com "desconto" de 2.
- 2º DV: pesos 1, 2, …, 9; DV = (soma % 11) − desconto (+11 se negativo), e 10 vira 0.
"""

from __future__ import annotations

from ._common import all_same, digits_of, weighted_sum

LENGTH = 11


def check_digits(base: str) -> str:
    """Calcula os 2 DVs a partir dos 9 dígitos-base."""
    digits = digits_of(base, LENGTH - 2)
    if digits is None:
        raise ValueError(f"a base da CNH tem 9 dígitos: {base!r}")

    d1 = weighted_sum(digits, range(9, 0, -1)) % 11
    discount = 0
    if d1 >= 10:
        d1, discount = 0, 2

    d2 = weighted_sum(digits, range(1, 10)) % 11 - discount
    if d2 < 0:
        d2 += 11
    if d2 >= 10:
        d2 = 0
    return f"{d1}{d2}"


def is_valid(value: str) -> bool:
    """True se `value` (com ou sem espaços) for uma CNH com DVs corretos."""
    digits = digits_of(value, LENGTH)
    if digits is None or all_same(digits):
        return False
    base = "".join(map(str, digits[:9]))
    return check_digits(base) == f"{digits[9]}{digits[10]}"
