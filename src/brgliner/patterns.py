"""Camada de regex: acha trechos com *formato* de documento e confere o DV de cada rótulo possível.

Esta camada não escolhe o rótulo final. Um número solto de 11 dígitos pode ser CPF, CNH, PIS ou
RENAVAM, e ela devolve os quatro candidatos, cada um com o resultado do seu DV. Quem decide é a
fusão (usando o rótulo do modelo, que lê o contexto) ou o baseline só-regex (`brgliner.regex_only`).

O que a regex garante é a **borda** exata do trecho, do primeiro ao último caractere do número.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from brgliner.validators import checksum_valid


@dataclass(frozen=True, slots=True)
class Candidate:
    """Um trecho com formato de documento e os rótulos que esse formato admite."""

    start: int
    end: int
    text: str
    # rótulo candidato → o DV confere? (None = rótulo sem DV, como cep ou placa)
    labels: dict[str, bool | None]


# --- Peças das expressões ------------------------------------------------------------------------

# Um número não pode começar nem terminar colado em outro dígito, nem num separador encostado em
# dígito: em "1.123.456.789-09" não existe CPF, e em "12345678909876" não existe CPF nem CNH.
_NUM_L = r"(?<!\d)(?<!\d[./-])"
_NUM_R = r"(?!\d)(?![./-]\d)"
_ALNUM_L = r"(?<![0-9A-Za-z])(?<![0-9A-Za-z][./-])"
_ALNUM_R = r"(?![0-9A-Za-z])(?![./-][0-9A-Za-z])"

# O que costuma vir entre a palavra-chave e o valor: "RG nº 1234567", "CEP: 01310100"…
_NUMBER_SIGN = r"\s*(?i:(?:n[º°o]?|número|numero)\.?\s*)?[:\-]?\s*"


def _num(core: str) -> str:
    return rf"{_NUM_L}(?:{core}){_NUM_R}"


def _alnum(core: str) -> str:
    return rf"{_ALNUM_L}(?:{core}){_ALNUM_R}"


def _after(keywords: str, value: str) -> str:
    """O valor só vale depois de uma palavra-chave; o span é só o valor (grupo `value`)."""
    return rf"(?i:\b(?:{keywords}))(?!\w){_NUMBER_SIGN}(?P<value>{value}){_NUM_R}"


_RG_VALUE = r"(?:[A-Z]{2}-?\s?)?\d{1,3}(?:\.?\d{3}){1,3}(?:-?[\dXx])?"
_PHONE = (
    r"(?:\+\s?55\s?)?\(\s?\d{2}\s?\)\s?9?\d{4}[- ]?\d{4}"  # (11) 91234-5678
    r"|(?:\+\s?55\s?)?\d{2} 9?\d{4}[- ]?\d{4}"  # 11 91234-5678
    r"|\+\s?55\s?\d{2}\s?9?\d{4}-?\d{4}"  # +5511912345678
    r"|9\d{4}-\d{4}"  # 91234-5678 (celular sem DDD)
)
_OAB_NUMBER = r"(?:n[º°o]?\.?\s?)?:?\s?\d{1,3}\.?\d{3}"
_OAB = (
    rf"(?i:\bOAB\s?[/-]?\s?[A-Z]{{2}}\s?{_OAB_NUMBER}){_NUM_R}"  # OAB/SP 123.456
    rf"|(?i:\bOAB\s?{_OAB_NUMBER}\s?/\s?[A-Z]{{2}})(?![A-Za-z])"  # OAB 123.456/SP
)
_EMAIL = r"(?<![\w.%+-])[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])"
_UUID = r"(?i:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
_ACCOUNT = r"\d{3,12}-?[\dXx]"
_BANK_ACCOUNT = (  # "ag. 1234 c/c 56789-0", "agência 0001, conta corrente nº 12345-6"
    r"(?i:\bag(?:[êe]ncia)?\.?)" + _NUMBER_SIGN + r"\d{3,5}(?:-[\dXx])?[\s,;]*(?i:e\s+)?"
    r"(?i:c/c|conta(?:[ -]corrente|\s+poupan[çc]a)?)\.?" + _NUMBER_SIGN + _ACCOUNT + _NUM_R
)


@dataclass(frozen=True, slots=True)
class _Pattern:
    label: str
    regex: re.Pattern[str]
    # Formato fraco demais para valer sozinho: só entra se o DV fechar.
    needs_valid_dv: bool = False


def _p(label: str, pattern: str, *, needs_valid_dv: bool = False) -> _Pattern:
    return _Pattern(label, re.compile(pattern), needs_valid_dv)


_PATTERNS: tuple[_Pattern, ...] = (
    # 11 dígitos: CPF (3.3.3-2), CNH (3 3 3 2), PIS (3.5.2-1) e RENAVAM (10-1).
    # Sem máscara, os quatro casam no mesmo trecho; o DV de cada um vai junto.
    _p("cpf", _num(r"\d{3}[. ]?\d{3}[. ]?\d{3}[-. ]?\d{2}")),
    _p("cnh", _num(r"\d{3} ?\d{3} ?\d{3} ?\d{2}")),
    _p("pis", _num(r"\d{3}\.?\d{5}\.?\d{2}-?\d")),
    _p("renavam", _num(r"\d{10}-?\d")),
    # CNPJ numérico (com ou sem máscara) e alfanumérico (com máscara). O alfanumérico sem máscara
    # só entra com DV válido: sem máscara nem DV, "CONSTITUICAO88" viraria um CNPJ.
    _p("cnpj", _num(r"\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}")),
    _p("cnpj", _alnum(r"[0-9A-Z]{2}\.[0-9A-Z]{3}\.[0-9A-Z]{3}/[0-9A-Z]{4}-\d{2}")),
    _p("cnpj", _alnum(r"[0-9A-Z]{12}\d{2}"), needs_valid_dv=True),
    _p("titulo_eleitor", _num(r"\d{4} ?\d{4} ?\d{4}")),
    _p("cns", _num(r"[127-9]\d{2} ?\d{4} ?\d{4} ?\d{4}")),
    _p("processo_cnj", _num(r"\d{7}-?\d{2}\.?\d{4}\.?\d\.?\d{2}\.?\d{4}")),
    # Sem DV: o formato com máscara basta; o número puro só depois da palavra-chave.
    _p("rg", _num(r"\d{1,2}\.\d{3}\.\d{3}-[\dXx]")),
    _p("rg", _after(r"rg|identidade", _RG_VALUE)),
    _p("cep", _num(r"\d{2}\.?\d{3}-\d{3}")),
    _p("cep", _after(r"cep", r"\d{8}")),
    _p("placa", _alnum(r"[A-Z]{3}-?\d{4}|[A-Z]{3}\d[A-Z]\d{2}")),  # antiga e Mercosul
    _p("oab", _OAB),
    _p("phone", _num(_PHONE)),
    _p("phone", _after(r"tel|telefone|cel|celular|whats|whatsapp|zap|fone", r"\d{10,11}")),
    _p("email", _EMAIL),
    _p("chave_pix", _alnum(_UUID)),  # só a chave aleatória; CPF/e-mail/telefone já têm rótulo
    _p("conta_bancaria", _BANK_ACCOUNT),
    _p("conta_bancaria", _after(r"c/c|conta corrente|conta poupan[çc]a|conta", _ACCOUNT)),
)

LABELS: tuple[str, ...] = tuple(dict.fromkeys(p.label for p in _PATTERNS))
"""Rótulos que a camada de regex consegue propor."""


def find_candidates(text: str) -> list[Candidate]:
    """Todos os trechos de `text` com formato de algum documento, ordenados pela posição.

    Trechos com as mesmas bordas viram um único `Candidate` com vários rótulos. Trechos que se
    sobrepõem com bordas diferentes (ex.: um telefone com e sem o +55) continuam separados: quem
    resolve a sobreposição é a fusão ou o baseline.
    """
    found: dict[tuple[int, int], dict[str, bool | None]] = {}
    for pattern in _PATTERNS:
        has_value_group = "value" in pattern.regex.groupindex
        for match in pattern.regex.finditer(text):
            start, end = match.span("value") if has_value_group else match.span()
            valid = checksum_valid(pattern.label, text[start:end])
            if pattern.needs_valid_dv and not valid:
                continue
            found.setdefault((start, end), {})[pattern.label] = valid

    candidates = [Candidate(s, e, text[s:e], labels) for (s, e), labels in found.items()]
    return sorted(candidates, key=lambda c: (c.start, -c.end))
