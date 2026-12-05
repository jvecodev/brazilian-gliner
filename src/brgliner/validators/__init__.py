"""Dígitos verificadores (DV) dos documentos brasileiros.

Cada módulo expõe duas funções:
- `is_valid(value)`: confere o DV de um valor com ou sem máscara;
- `check_digits(base)`: calcula o DV a partir da base, usado para *gerar* números válidos
  (dados sintéticos da fase 2 e a estratégia `fake` do anonimizador).

`VALIDATORS` liga cada rótulo ao seu `is_valid`. Rótulos sem DV (rg, placa, cep…) ficam de fora:
para eles, `checksum_valid` é sempre None.
"""

from __future__ import annotations

from collections.abc import Callable

from . import cnh, cnpj, cns, cpf, pis, processo_cnj, renavam, titulo_eleitor

VALIDATORS: dict[str, Callable[[str], bool]] = {
    "cpf": cpf.is_valid,
    "cnpj": cnpj.is_valid,
    "cnh": cnh.is_valid,
    "pis": pis.is_valid,
    "titulo_eleitor": titulo_eleitor.is_valid,
    "cns": cns.is_valid,
    "processo_cnj": processo_cnj.is_valid,
    "renavam": renavam.is_valid,
}


def checksum_valid(label: str, value: str) -> bool | None:
    """DV de `value` como `label`: True/False, ou None se o rótulo não tem DV."""
    validator = VALIDATORS.get(label)
    return None if validator is None else validator(value)


__all__ = [
    "VALIDATORS",
    "checksum_valid",
    "cnh",
    "cnpj",
    "cns",
    "cpf",
    "pis",
    "processo_cnj",
    "renavam",
    "titulo_eleitor",
]
