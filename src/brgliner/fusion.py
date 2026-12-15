

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from brgliner.patterns import Candidate, find_candidates
from brgliner.regex_only import PRIORITY, detect, keyword_label
from brgliner.spans import Span
from brgliner.validators import VALIDATORS, checksum_valid

STRONG_DV: frozenset[str] = frozenset({"cpf", "cnpj", "cnh", "titulo_eleitor", "processo_cnj"})
"""Rótulos com DV de 2 dígitos: um número aleatório passa só 1 vez em 100."""


def fuse(text: str, model_spans: Sequence[Span]) -> list[Span]:
    """Spans finais de `text`: os da regex (calculados aqui) fundidos com os do modelo."""
    candidates = find_candidates(text)
    regex = detect(text)
    model = _non_overlapping(model_spans, key=lambda s: (s.score, s.end - s.start))

    final: list[Span] = []
    tagged = [("regex", s) for s in regex] + [("model", s) for s in model]
    for group in _groups(tagged):
        rs = [s for source, s in group if source == "regex"]
        ms = [s for source, s in group if source == "model"]
        if not rs or not ms:
            final += rs + ms
        elif len(rs) == 1 and len(ms) == 1:
            final.append(_pair(text, rs[0], ms[0], candidates))
        else:
            final += _non_overlapping(rs + ms, key=lambda s: (s.end - s.start, s.score))
    return sorted((_with_checksum(s) for s in final), key=lambda s: (s.start, s.end))


def _pair(text: str, r: Span, m: Span, candidates: Sequence[Candidate]) -> Span:
    """Um span da regex contra um do modelo, no mesmo trecho (passos 4b-4d)."""
    if m.label == "chave_pix":
        return Span(r.start, r.end, "chave_pix", r.text, m.score)

    cand = _best_candidate(m, candidates)
    if cand is not None:
        label = m.label
        others_valid = [
            lab
            for lab in PRIORITY
            if lab != label and lab in STRONG_DV and cand.labels.get(lab) is True
        ]
        dv_contradicts = cand.labels[label] is False and others_valid
        if dv_contradicts and keyword_label(text, cand) != label:
            label = r.label if r.label in others_valid else others_valid[0]
        return Span(cand.start, cand.end, label, cand.text, m.score, cand.labels[label])

    if m.label in VALIDATORS:
        return r
    return r if r.label in STRONG_DV and r.checksum_valid is True else m


def _best_candidate(m: Span, candidates: Sequence[Candidate]) -> Candidate | None:
    """O candidato da regex com o rótulo do modelo que mais se sobrepõe ao span do modelo."""
    best, best_overlap = None, 0
    for c in candidates:
        if m.label not in c.labels:
            continue
        overlap = min(c.end, m.end) - max(c.start, m.start)
        if overlap > best_overlap:
            best, best_overlap = c, overlap
    return best


def _groups(tagged: Iterable[tuple[str, Span]]) -> list[list[tuple[str, Span]]]:
    """Agrupa spans que se sobrepõem (direta ou indiretamente), varrendo da esquerda à direita."""
    groups: list[list[tuple[str, Span]]] = []
    group_end = -1
    for source, span in sorted(tagged, key=lambda item: (item[1].start, item[1].end)):
        if groups and span.start < group_end:
            groups[-1].append((source, span))
            group_end = max(group_end, span.end)
        else:
            groups.append([(source, span)])
            group_end = span.end
    return groups


def _non_overlapping(spans: Iterable[Span], key: Callable[[Span], tuple]) -> list[Span]:
    """Escolha gulosa: o maior `key` primeiro, descartando o que encostar nele."""
    chosen: list[Span] = []
    for span in sorted(spans, key=key, reverse=True):
        if not any(span.overlaps(other) for other in chosen):
            chosen.append(span)
    return chosen


def _with_checksum(span: Span) -> Span:
    if span.checksum_valid is not None:
        return span
    valid = checksum_valid(span.label, span.text)
    if valid is None:
        return span
    return Span(span.start, span.end, span.label, span.text, span.score, valid)
