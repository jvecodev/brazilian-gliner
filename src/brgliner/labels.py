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

# Descrições em inglês: é assim que o modelo vê cada rótulo, no treino e na inferência. Os
# checkpoints da Fastino e da urchade foram treinados com rótulos em inglês, e um nome como
# "titulo_eleitor" não diz nada a um modelo zero-shot. Curtas (≤ 8 palavras) para também servirem
# de rótulo no GLiNER v1, que não aceita descrição separada.
DESCRIPTIONS: dict[str, str] = {
    "cpf": "Brazilian CPF individual taxpayer number",
    "cnpj": "Brazilian CNPJ company registration number",
    "rg": "Brazilian RG identity card number",
    "cnh": "Brazilian CNH driver's license number",
    "pis": "Brazilian PIS/PASEP social security number",
    "titulo_eleitor": "Brazilian voter registration card number",
    "cns": "Brazilian CNS national health card number",
    "processo_cnj": "Brazilian court case number",
    "oab": "Brazilian OAB lawyer registration number",
    "placa": "vehicle license plate",
    "renavam": "Brazilian RENAVAM vehicle registration number",
    "chave_pix": "PIX payment key",
    "conta_bancaria": "bank branch and account number",
    "cep": "Brazilian CEP postal code",
    "person": "person name",
    "address": "street address",
    "phone": "phone number",
    "email": "email address",
    "birth_date": "date of birth",
}
assert set(DESCRIPTIONS) == set(ALL_LABELS)
