"""Baseline 1: detecção só com regex + DV, sem modelo.

Serve de régua: o modelo treinado só se justifica se for melhor do que isto. Como não há modelo
para ler o contexto, o rótulo de cada trecho é escolhido por regras simples, nesta ordem:

1. palavra-chave logo antes do trecho ("CNH nº 12345678900" → cnh), a mais próxima vence;
2. senão, o primeiro rótulo com DV válido, na ordem de `PRIORITY`;
3. senão, um rótulo sem DV (placa, cep, e-mail…), cujo formato já é específico;
4. senão, o trecho é descartado (ex.: 11 dígitos soltos sem nenhum DV válido).

Uso:
    python -m brgliner.regex_only "Meu CPF é 123.456.789-09 e a placa ABC1D23."
"""

from __future__ import annotations

import argparse
import re

from brgliner.patterns import Candidate, find_candidates
from brgliner.spans import Span

# Quantos caracteres antes do trecho procurar a palavra-chave.
WINDOW = 40

PRIORITY: tuple[str, ...] = (
    "cpf",
    "cnpj",
    "processo_cnj",
    "cns",
    "titulo_eleitor",
    "pis",
    "cnh",
    "renavam",
    "rg",
    "cep",
    "phone",
    "placa",
    "oab",
    "email",
    "chave_pix",
    "conta_bancaria",
)

_KEYWORDS: dict[str, re.Pattern[str]] = {
    label: re.compile(pattern, re.IGNORECASE)
    for label, pattern in {
        "cpf": r"\bcpf\b|cadastro de pessoas? f[íi]sicas?",
        "cnpj": r"\bcnpj\b",
        "cnh": r"\bcnh\b|habilita[çc][ãa]o",
        "pis": r"\bpis\b|\bpasep\b|\bnit\b|\bnis\b",
        "renavam": r"\brenavam\b",
        "titulo_eleitor": r"t[íi]tulo (?:de )?eleitor|t[íi]tulo eleitoral|\beleitor",
        "cns": r"\bcns\b|cart[ãa]o (?:nacional )?(?:de |do )?(?:sa[úu]de|sus)|\bsus\b",
        "processo_cnj": r"\bprocesso\b|\bautos\b",
        "rg": r"\brg\b|identidade",
        "cep": r"\bcep\b",
        "phone": r"\btel|\bcel|whats|\bzap\b|\bfone\b",
    }.items()
}


def keyword_label(text: str, candidate: Candidate) -> str | None:
    """O rótulo do candidato cuja palavra-chave aparece mais perto, logo antes do trecho."""
    window = text[max(0, candidate.start - WINDOW) : candidate.start]
    closest, closest_end = None, -1
    for label in candidate.labels:
        keyword = _KEYWORDS.get(label)
        for match in keyword.finditer(window) if keyword else ():
            if match.end() > closest_end:
                closest, closest_end = label, match.end()
    return closest


def _choose_label(text: str, candidate: Candidate) -> tuple[str, bool] | None:
    """(rótulo, achou palavra-chave?) para o candidato, ou None para descartar."""
    closest = keyword_label(text, candidate)
    if closest is not None:
        return closest, True

    for wanted in (True, None):  # primeiro DV válido, depois rótulos sem DV
        for label in PRIORITY:
            if label in candidate.labels and candidate.labels[label] is wanted:
                return label, False
    return None


def detect(text: str) -> list[Span]:
    """Spans sem sobreposição, ordenados pela posição.

    Quando dois candidatos se sobrepõem, vence quem tem palavra-chave, depois quem tem DV
    válido, depois o trecho mais longo.
    """
    ranked: list[tuple[tuple[bool, bool, int], Span]] = []
    for candidate in find_candidates(text):
        choice = _choose_label(text, candidate)
        if choice is None:
            continue
        label, by_keyword = choice
        valid = candidate.labels[label]
        span = Span(candidate.start, candidate.end, label, candidate.text, checksum_valid=valid)
        ranked.append(((by_keyword, valid is True, span.end - span.start), span))

    chosen: list[Span] = []
    for _, span in sorted(ranked, key=lambda item: item[0], reverse=True):
        if not any(span.overlaps(other) for other in chosen):
            chosen.append(span)
    return sorted(chosen, key=lambda s: s.start)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline só-regex do brgliner")
    parser.add_argument("text", help="texto a analisar")
    args = parser.parse_args()
    for span in detect(args.text):
        dv = {True: "DV ok", False: "DV inválido", None: "sem DV"}[span.checksum_valid]
        print(f"{span.label:<15} {span.text!r:<28} [{span.start}:{span.end}] {dv}")


if __name__ == "__main__":
    main()
