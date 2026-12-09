"""Preenche textos com placeholders: "Eu, {PERSON_1}, CPF {CPF_1}" → texto + spans com offsets.

O LLM (ou um template) escreve só o texto com placeholders; os valores sensíveis vêm dos nossos
geradores. Como sabemos onde cada valor entrou, os offsets das entidades saem exatos e de graça.

- O mesmo placeholder repetido recebe o mesmo valor, e o número diferencia entidades distintas do
  mesmo tipo ({PERSON_1} e {PERSON_2}).
- Placeholders negativos ({PEDIDO_1}, {NOTA_FISCAL_1}… ver `negatives.py`) recebem um valor mas
  não viram entidade.
- O gênero do nome acompanha o texto: "da {PERSON_1}" recebe um nome feminino.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from brgliner.labels import ALL_LABELS
from brgliner.spans import Span
from brgliner_data.generators import ValueGenerator
from brgliner_data.negatives import NEGATIVES

PLACEHOLDER = re.compile(r"\{([A-Z_]+?)_(\d+)\}")
_LABEL_BY_NAME = {label.upper(): label for label in ALL_LABELS}

# Palavras antes do nome → gênero. ("a" também é preposição, mas o erro é só de concordância.)
_MALE = {"o", "do", "ao", "pelo", "no", "sr", "sr.", "senhor", "dr", "dr.", "doutor", "prezado",
         "caro", "querido", "seu", "meu", "amigo", "filho", "pai", "irmão", "outorgado", "relator",
         "ministro", "desembargador", "juiz", "autor", "réu", "advogado", "procurador",
         "promotor", "apelado", "requerido"}  # fmt: skip
_FEMALE = {"a", "da", "à", "pela", "na", "sra", "sra.", "senhora", "dra", "dra.", "doutora",
           "prezada", "cara", "querida", "dona", "minha", "amiga", "filha", "mãe", "irmã",
           "outorgada", "relatora", "ministra", "desembargadora", "juíza", "autora", "ré",
           "advogada", "procuradora", "promotora", "apelada", "requerida"}  # fmt: skip
_LAST_WORDS = re.compile(r"((?:[^\s{}]+\s+){0,2}[^\s{}]+)\s*$")


class TemplateError(ValueError):
    """Placeholder desconhecido ou malformado (comum em texto escrito pelo LLM)."""


@dataclass(frozen=True, slots=True)
class Filled:
    text: str
    spans: list[Span]
    corrupted: list[Span] = field(default_factory=list)  # spans com DV corrompido de propósito


def placeholders_in(template: str) -> list[str]:
    """Rótulos citados no template, sem repetição: '{CPF_1} {PEDIDO_1} {CPF_2}' → ['cpf']."""
    labels = []
    for match in PLACEHOLDER.finditer(template):
        name = match.group(1)
        if name in NEGATIVES:
            continue
        label = _LABEL_BY_NAME.get(name)
        if label is None:
            raise TemplateError(f"placeholder desconhecido: {match.group(0)}")
        if label not in labels:
            labels.append(label)
    return labels


def gender_hint(text_before: str) -> str | None:
    """Gênero sugerido pelas até 3 palavras antes do nome; a mais próxima vence.

    '… falando da' → 'f'; 'a eminente' → 'f'; 'MINISTRA' → 'f'; sem pista → None.
    """
    match = _LAST_WORDS.search(text_before)
    if match is None:
        return None
    for word in reversed(match.group(1).split()):
        word = word.lower().strip(",;:(")
        if word in _MALE:
            return "m"
        if word in _FEMALE:
            return "f"
    return None


def fill(
    template: str, generator: ValueGenerator, *, genders: dict[str, str] | None = None
) -> Filled:
    """Troca cada placeholder por um valor gerado e registra onde ele ficou no texto final.

    `genders` fixa o gênero de um nome ({"PERSON_1": "f"}); sem isso, vale a pista do artigo.
    """
    if leftover := re.search(r"\{[^}]*\}", PLACEHOLDER.sub("", template)):
        raise TemplateError(f"placeholder malformado: {leftover.group(0)}")
    genders = genders or {}

    values: dict[str, tuple[str, bool]] = {}  # "{CPF_1}" → (valor, corrompido?)
    parts: list[str] = []
    spans: list[Span] = []
    corrupted: list[Span] = []
    cursor = 0  # posição no template
    length = 0  # tamanho do texto final montado até agora

    for match in PLACEHOLDER.finditer(template):
        name, key = match.group(1), match.group(0)
        label = _LABEL_BY_NAME.get(name)
        if label is None and name not in NEGATIVES:
            raise TemplateError(f"placeholder desconhecido: {key}")
        if key not in values:
            if label is None:
                values[key] = (generator.generate_negative(name), False)
            else:
                gender = genders.get(key[1:-1]) or (
                    gender_hint(template[: match.start()]) if label == "person" else None
                )
                value = generator.generate(label, gender=gender)
                values[key] = (value.text, value.corrupted)
        text, is_corrupted = values[key]
        if name == "VALOR" and template[: match.start()].rstrip().endswith("R$"):
            text = text.removeprefix("R$ ")  # o texto já escreveu "R$ {VALOR_1}"

        before = template[cursor : match.start()]
        parts.append(before)
        length += len(before)
        if label is not None:
            span = Span(length, length + len(text), label, text, checksum_valid=None)
            spans.append(span)
            if is_corrupted:
                corrupted.append(span)
        parts.append(text)
        length += len(text)
        cursor = match.end()

    parts.append(template[cursor:])
    return Filled("".join(parts), spans, corrupted)
