"""Os rótulos da v1 (ver a seção "Entidades da v1" do README)."""

from __future__ import annotations

BR_IDS: tuple[str, ...] = (
    "cpf",
    "cnpj",
    "rg",
    "cnh",
    "pis",
    "titulo_eleitor",
    "cns",
    "processo_cnj",
    "oab",
    "placa",
    "renavam",
    "chave_pix",
    "conta_bancaria",
    "cep",
)
GENERIC: tuple[str, ...] = ("person", "address", "phone", "email", "birth_date")
ALL_LABELS: tuple[str, ...] = BR_IDS + GENERIC

# O processo CNJ formatado ocupa 9 "palavras" (0000001-39 . 2024 . 8 . 26 . 0100), e o modelo base
# só enxerga spans de até 8 (max_width). Formato único + DV módulo 97: a regex resolve sozinha.
REGEX_ONLY: tuple[str, ...] = ("processo_cnj",)

MODEL_LABELS: tuple[str, ...] = tuple(label for label in ALL_LABELS if label not in REGEX_ONLY)
"""Rótulos que o GLiNER aprende no fine-tuning."""

MAX_SPAN_WORDS = 8
"""`max_width` do checkpoint base: o maior span, em palavras, que o modelo consegue prever."""
