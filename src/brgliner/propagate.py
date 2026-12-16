

from __future__ import annotations

import re
from collections.abc import Sequence

from brgliner.spans import Span

MIN_EXACT_CHARS = 4
"""Repetições exatas mais curtas que isto não propagam (um "12" ou "Ana" solto é ambíguo)."""

PARTICLES = frozenset({"de", "da", "do", "das", "dos", "e", "di", "du", "del"})
_NAME_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_SAINT_BEFORE = re.compile(r"(?:São|Santa|Santo|Sto\.|Sta\.)\s+$")
_TREATMENT_BEFORE = re.compile(
    r"(?i:\b(?:sr|sra|srta|dr|dra|prof|profa|des|min)\.?|\bdona|\bseu)\s+$"
)
_COMPANY_AFTER = re.compile(r"\s*(?:S\.?/?A\b|Ltda|LTDA|EIRELI|ME\b|&\s*Cia|e Cia\b)")
# O "e" não junta partes: em "Carla Rocha e Mendes da Rocha" são duas pessoas. Um "Souza e Silva"
# sai em dois pedaços, mas continua mascarado; juntar duas pessoas num span só seria pior.
_GAP_INSIDE_NAME = re.compile(rf"\s+(?:(?:{'|'.join(sorted(PARTICLES - {'e'}))})\s+)?")


def propagate(text: str, spans: Sequence[Span]) -> list[Span]:
    """`spans` mais as outras aparições do que eles marcam, sem sobreposição e em ordem."""
    out = list(spans)

    def free(start: int, end: int) -> bool:
        return not any(s.start < end and start < s.end for s in out)

    for span in spans:  # 1. repetições exatas
        if len(span.text) < MIN_EXACT_CHARS:
            continue
        for m in _whole(re.escape(span.text), text):
            if span.label == "person" and _COMPANY_AFTER.match(text, m.end()):
                continue
            if free(m.start(), m.end()):
                out.append(Span(m.start(), m.end(), span.label, span.text, span.score,
                                span.checksum_valid))  # fmt: skip

    # 2. partes do nome: o que já está marcado sai ANTES de juntar vizinhas, senão o "Rocha" de
    # "Carla Mendes Rocha e Carla" puxaria o segundo "Carla" para dentro do nome já marcado.
    parts = _name_parts(text, [s for s in spans if s.label == "person"])
    for start, end, score, has_first in _merge(text, [p for p in parts if free(p[0], p[1])]):
        before = text[max(0, start - 12) : start]
        if not (has_first or _TREATMENT_BEFORE.search(before)):
            continue  # sobrenome sozinho, sem "Sr."/"Dra." antes: pode ser empresa ou lugar
        if _COMPANY_AFTER.match(text, end):
            continue
        out.append(Span(start, end, "person", text[start:end], score))
    return sorted(out, key=lambda s: (s.start, s.end))


def trim_names(spans: Sequence[Span]) -> list[Span]:
    """Tira palavras em minúscula do FIM de um nome que tem maiúsculas: "Maria confirma" → "Maria".

    O modelo às vezes estica o nome sobre o verbo seguinte. Partículas no meio ("Mendes da Rocha")
    ficam, e nomes todo em minúsculo ("aqui é a carla rocha", comum em chat) não são tocados.
    """
    out = []
    for span in spans:
        words = list(_NAME_WORD.finditer(span.text))
        if span.label != "person" or not any(w.group()[0].isupper() for w in words):
            out.append(span)
            continue
        while words and not words[-1].group()[0].isupper():
            words.pop()
        end = span.start + words[-1].end()
        out.append(Span(span.start, end, span.label, span.text[: end - span.start], span.score))
    return out


def _whole(pattern: str, text: str):
    """Casamentos que não começam nem terminam no meio de uma palavra ou número."""
    return re.finditer(rf"(?<!\w){pattern}(?!\w)", text)


Part = tuple[int, int, float, bool]  # início, fim, confiança, é primeiro nome?


def _name_parts(text: str, people: Sequence[Span]) -> list[Part]:
    words: dict[str, tuple[float, bool]] = {}
    for person in people:
        for i, word in enumerate(_NAME_WORD.findall(person.text)):
            if len(word) >= 3 and word.casefold() not in PARTICLES and word[0].isupper():
                for form in (word, word.upper()):
                    old_score, old_first = words.get(form, (0.0, False))
                    words[form] = (max(old_score, person.score), old_first or i == 0)

    hits = []
    for word, (score, is_first) in words.items():
        for m in _whole(re.escape(word), text):
            if not _SAINT_BEFORE.search(text[max(0, m.start() - 8) : m.start()]):
                hits.append((m.start(), m.end(), score, is_first))
    return hits


def _merge(text: str, hits: list[Part]) -> list[Part]:
    """Junta partes vizinhas ("Carla" + "Rocha", "Mendes" + "da" + "Rocha") num span só."""
    merged: list[Part] = []
    for start, end, score, is_first in sorted(hits):
        if merged and _GAP_INSIDE_NAME.fullmatch(text[merged[-1][1] : start]):
            m_start, _, m_score, m_first = merged[-1]
            merged[-1] = (m_start, end, min(m_score, score), m_first or is_first)
        else:
            merged.append((start, end, score, is_first))
    return merged
