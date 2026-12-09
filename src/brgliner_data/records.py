"""Converte (texto, spans) para o formato de treino da gliner2 e confere se o modelo vê cada span.

Formato de uma linha do JSONL (as entidades vão com offsets, não só com o texto):

    {"input": "Eu, Maria Souza, CPF 123.456.789-09",
     "output": {"entities": {"person": [{"text": "Maria Souza", "start": 4, "end": 15}],
                             "cpf": [{"text": "123.456.789-09", "start": 21, "end": 35}],
                             "cnh": [], ...}}}

Todos os rótulos de `MODEL_LABELS` aparecem em toda linha, mesmo vazios: `"cnh": []` ensina que
"cnh foi procurado e não existe neste texto" — é assim que os negativos difíceis funcionam.
"""

from __future__ import annotations

from collections.abc import Iterable

from gliner2.processing.word_splitter import WhitespaceTokenSplitter

from brgliner.labels import MAX_SPAN_WORDS, MODEL_LABELS
from brgliner.spans import Span

_split = WhitespaceTokenSplitter()


def word_count(text: str) -> int:
    """Quantas "palavras" a gliner2 enxerga: 'Rua X, 42' → 4 (a vírgula conta)."""
    return sum(1 for _ in _split(text, lower=False))


def alignment_problems(text: str, spans: Iterable[Span]) -> list[str]:
    """Spans que a gliner2 descartaria em silêncio no treino.

    A gliner2 divide o texto em palavras e só aproveita spans que começam e terminam em fronteira
    de palavra (em "CPF12345678909" o número não é uma palavra) e que têm até `MAX_SPAN_WORDS`
    palavras.
    """
    words = [(start, end) for _, start, end in _split(text, lower=False)]
    starts = {start for start, _ in words}
    ends = {end for _, end in words}
    problems = []
    for span in spans:
        if span.start not in starts or span.end not in ends:
            problems.append(f"{span.label} {span.text!r} não cai em fronteira de palavra")
            continue
        n_words = sum(1 for start, end in words if span.start <= start and end <= span.end)
        if n_words > MAX_SPAN_WORDS:
            problems.append(f"{span.label} {span.text!r} tem {n_words} palavras (máx. 8)")
    return problems


def to_record(text: str, spans: Iterable[Span], labels: Iterable[str] = MODEL_LABELS) -> dict:
    """Uma linha do JSONL de treino. Spans de rótulos fora de `labels` ficam de fora."""
    entities: dict[str, list[dict]] = {label: [] for label in labels}
    for span in sorted(spans, key=lambda s: s.start):
        if span.label in entities:
            entities[span.label].append({"text": span.text, "start": span.start, "end": span.end})
    return {"input": text, "output": {"entities": entities}}
