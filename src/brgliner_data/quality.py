"""Checagens automáticas de um texto com placeholders escrito pelo LLM.

Um texto reprovado é descartado (sair barato é a vantagem de gerar dados): melhor jogar fora do
que treinar com um exemplo que ensina errado.
"""

from __future__ import annotations

from brgliner.labels import MODEL_LABELS
from brgliner.patterns import find_candidates
from brgliner_data.generators import ValueGenerator
from brgliner_data.placeholders import PLACEHOLDER, TemplateError, fill, placeholders_in
from brgliner_data.records import alignment_problems

MIN_WORDS, MAX_WORDS = 20, 200


def missing_labels(template: str, required: list[str]) -> list[str]:
    """Rótulos pedidos no prompt que o LLM não usou. É só um aviso: o texto continua bom para o
    treino, e o balanço entre rótulos é controlado na montagem do dataset."""
    try:
        used = placeholders_in(template)
    except TemplateError:
        return []
    return [label for label in required if label not in used]


def template_problems(template: str, generator: ValueGenerator) -> list[str]:
    """Lista de problemas que reprovam o texto (vazia = aprovado)."""
    try:
        filled = fill(template, generator)
    except TemplateError as error:
        return [str(error)]

    problems = []

    # Dado "de verdade" escrito pelo LLM (ex.: um CPF inventado) ficaria sem rótulo no treino.
    without_placeholders = PLACEHOLDER.sub(" ", template)
    if leaks := find_candidates(without_placeholders):
        problems.append(f"valor escrito por extenso: {', '.join(c.text for c in leaks)}")

    n_words = len(without_placeholders.split()) + len(PLACEHOLDER.findall(template))
    if not MIN_WORDS <= n_words <= MAX_WORDS:
        problems.append(f"{n_words} palavras (esperado {MIN_WORDS}–{MAX_WORDS})")

    # Só os rótulos que o modelo aprende precisam caber nas palavras dele (o CNJ é da regex).
    model_spans = [span for span in filled.spans if span.label in MODEL_LABELS]
    problems.extend(alignment_problems(filled.text, model_spans))
    return problems
