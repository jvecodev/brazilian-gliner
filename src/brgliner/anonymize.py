"""Anonimizador: troca cada span detectado por uma etiqueta, uma máscara ou um valor falso.

| Estratégia | "Meu CPF é 529.982.247-25"  | Para quê                                          |
|------------|-----------------------------|---------------------------------------------------|
| `tag`      | "Meu CPF é [CPF]"           | o mais seguro; bom para mandar texto a um LLM     |
| `mask`     | "Meu CPF é ***.982.247-**"  | o padrão do governo para CPF; o resto vira `*`    |
| `fake`     | "Meu CPF é 318.004.562-90"  | texto realista para testes, demos e treino        |

No `fake`, os documentos saem com **DV válido e no mesmo formato** (com ou sem máscara), e o
valor é **consistente**: dentro de uma chamada de `apply`, o mesmo CPF vira sempre o mesmo CPF
falso, e "Maria Souza" … "Maria" viram "Ana Lima" … "Ana". Assim o texto continua fazendo sentido.

A máscara preserva o comprimento e a pontuação: "Maria Souza" → "***** *****". Isso revela o
tamanho do nome; se isso importa, use `tag`.
"""

from __future__ import annotations

import random
import re
import unicodedata
import uuid
from collections.abc import Callable, Sequence

from brgliner.spans import Span
from brgliner.validators import cnh, cnpj, cns, cpf, pis, processo_cnj, renavam, titulo_eleitor

STRATEGIES = ("tag", "mask", "fake")

# Listas pequenas embutidas: o pacote de inferência não depende do Faker.
FIRST_NAMES = (
    "Ana", "Beatriz", "Camila", "Daniela", "Eduarda", "Fernanda", "Gabriela", "Helena", "Isabela",
    "Juliana", "Larissa", "Mariana", "Natália", "Patrícia", "Renata", "Sofia", "Tatiane", "Vitória",
    "André", "Bruno", "Carlos", "Diego", "Eduardo", "Felipe", "Gustavo", "Henrique", "Igor",
    "João", "Lucas", "Marcelo", "Nicolas", "Otávio", "Paulo", "Rafael", "Samuel", "Thiago",
)  # fmt: skip
LAST_NAMES = (
    "Almeida", "Barbosa", "Cardoso", "Carvalho", "Castro", "Costa", "Dias", "Ferreira", "Gomes",
    "Lima", "Lopes", "Martins", "Melo", "Moreira", "Nunes", "Oliveira", "Pereira", "Ribeiro",
    "Rocha", "Santos", "Silva", "Soares", "Souza", "Teixeira", "Vieira",
)  # fmt: skip
STREETS = (
    "das Flores", "São João", "Sete de Setembro", "XV de Novembro", "das Palmeiras",
    "Santos Dumont", "Tiradentes", "Brasil", "Getúlio Vargas", "Dom Pedro II", "dos Ipês",
)  # fmt: skip
STREET_TYPES = ("Rua", "Avenida", "Av.", "Travessa", "Alameda", "Praça", "Estrada", "Rodovia")
MONTHS = (
    "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
    "setembro", "outubro", "novembro", "dezembro",
)  # fmt: skip

_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_NUMERIC_DATE = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{2}|\d{4})")
_WRITTEN_DATE = re.compile(rf"(\d{{1,2}}) de ({'|'.join(MONTHS)}) de (\d{{4}})", re.IGNORECASE)


class Anonymizer:
    def __init__(self, strategy: str = "tag", *, seed: int | None = None) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"estratégia desconhecida {strategy!r}; use uma de {STRATEGIES}")
        self.strategy = strategy
        self.seed = seed

    def apply(self, text: str, spans: Sequence[Span]) -> str:
        """`text` com cada span substituído. Os spans não podem se sobrepor (o `Detector` já
        devolve assim)."""
        ordered = sorted(spans, key=lambda s: s.start)
        for a, b in zip(ordered, ordered[1:], strict=False):
            if a.overlaps(b):
                raise ValueError(f"spans sobrepostos: {a} e {b}")
        for s in ordered:
            if text[s.start : s.end] != s.text:
                raise ValueError(f"o span não corresponde ao texto: {s}")

        replace = self._replacer()
        pieces, last = [], 0
        for s in ordered:
            pieces += [text[last : s.start], replace(s)]
            last = s.end
        pieces.append(text[last:])
        return "".join(pieces)

    def _replacer(self) -> Callable[[Span], str]:
        if self.strategy == "tag":
            return lambda s: f"[{s.label.upper()}]"
        if self.strategy == "mask":
            return mask
        return _Faker(random.Random(self.seed)).replace  # um Faker por chamada: memória própria


# --- mask ----------------------------------------------------------------------------------------


def mask(span: Span) -> str:
    """Troca letras e dígitos por `*`, mantendo a pontuação. No CPF, segue o padrão do governo
    (Portal da Transparência): esconde os 3 primeiros e os 2 últimos dígitos."""
    if span.label == "cpf" and sum(c.isdigit() for c in span.text) == 11:
        out, seen = [], 0
        for c in span.text:
            if c.isdigit():
                out.append("*" if seen < 3 or seen >= 9 else c)
                seen += 1
            else:
                out.append(c)
        return "".join(out)
    return "".join("*" if c.isalnum() else c for c in span.text)


# --- fake ----------------------------------------------------------------------------------------


def _fill_digits(template: str, digits: str) -> str:
    """Põe `digits` nas posições dos dígitos (e letras) de `template`, mantendo a pontuação."""
    it = iter(digits)
    return "".join(next(it) if c.isalnum() else c for c in template)


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


class _Faker:
    """Gera valores falsos e lembra o que já trocou, para a troca ser consistente."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.memory: dict[tuple[str, str], str] = {}
        self.first_names: dict[str, str] = {}

    def replace(self, span: Span) -> str:
        key = (span.label, self._key(span))
        if key not in self.memory:
            self.memory[key] = self._new(span)
        value = self.memory[key]
        # Mesmo documento com outra máscara ("12345678909" e "123.456.789-09"): mesmos dígitos.
        if span.label in self._DOCUMENTS and _alnum_count(value) == _alnum_count(span.text):
            return _fill_digits(span.text, "".join(c for c in value if c.isalnum()))
        return value

    def _key(self, span: Span) -> str:
        if span.label in self._DOCUMENTS:
            return "".join(c for c in span.text if c.isalnum()).upper()
        return span.text.casefold()

    def _new(self, span: Span) -> str:
        make = getattr(self, f"_{span.label}", None)
        for _ in range(10):  # o falso não pode, por azar, ser igual ao original
            value = make(span.text) if make else self._digits_like(span.text)
            if value != span.text:
                return value
        return value

    # Documentos: DV válido, no formato do original.
    def _d(self, n: int) -> str:
        return "".join(self.rng.choice("0123456789") for _ in range(n))

    def _document(self, text: str, full: str) -> str:
        if _alnum_count(text) != len(full):  # formato inesperado: só troca os dígitos
            return self._digits_like(text)
        return _fill_digits(text, full)

    def _cpf(self, text: str) -> str:
        base = self._d(9)
        return self._document(text, base + cpf.check_digits(base))

    def _cnh(self, text: str) -> str:
        base = self._d(9)
        return self._document(text, base + cnh.check_digits(base))

    def _pis(self, text: str) -> str:
        base = self._d(10)
        return self._document(text, base + pis.check_digits(base))

    def _renavam(self, text: str) -> str:
        base = self._d(10)
        return self._document(text, base + renavam.check_digits(base))

    def _cnpj(self, text: str) -> str:
        base = self._d(8) + "0001"
        return self._document(text, base + cnpj.check_digits(base))

    def _titulo_eleitor(self, text: str) -> str:
        base = self._d(8) + f"{self.rng.randint(1, 28):02d}"  # 8 sequenciais + UF
        return self._document(text, base + titulo_eleitor.check_digits(base))

    def _cns(self, text: str) -> str:
        base = self.rng.choice("12") + self._d(10)
        return self._document(text, base + cns.check_digits(base))

    def _processo_cnj(self, text: str) -> str:
        sequential = self._d(7)
        rest = f"{self.rng.randint(1995, 2026)}8{self.rng.randint(1, 27):02d}{self._d(4)}"
        return self._document(
            text, sequential + processo_cnj.check_digits(sequential + rest) + rest
        )

    _DOCUMENTS = frozenset(
        ("cpf", "cnh", "pis", "renavam", "cnpj", "titulo_eleitor", "cns", "processo_cnj")
    )

    # Sem DV: troca dígitos por dígitos e letras por letras, mantendo o resto.
    def _digits_like(self, text: str) -> str:
        out = []
        for i, c in enumerate(text):
            if c.isdigit():
                first = i == 0 or not text[i - 1].isdigit()
                out.append(self.rng.choice("123456789" if first else "0123456789"))
            else:
                out.append(c)
        return "".join(out)

    def _placa(self, text: str) -> str:
        def swap(c: str) -> str:
            if c.isalpha():
                return self.rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            return self.rng.choice("0123456789") if c.isdigit() else c

        return "".join(swap(c) for c in text)

    def _phone(self, text: str) -> str:
        # Mantém o "+55": o código do país não identifica ninguém.
        if text.startswith("+55"):
            return "+55" + self._digits_like(text[3:])
        return self._digits_like(text)

    # PII genérica.
    def _person(self, text: str) -> str:
        words = text.split()
        if not words:
            return text
        # Nenhuma palavra do nome verdadeiro pode reaparecer no falso: "Carla Mendes Rocha" não
        # pode virar "Isabela Rocha Vieira", que entregaria o sobrenome.
        real = {w.casefold() for w in words}
        first = self.first_names.get(words[0].casefold())
        if first is None:
            first = self.rng.choice([n for n in FIRST_NAMES if n.casefold() not in real])
            self.first_names[words[0].casefold()] = first
        surnames = self.rng.sample(
            [n for n in LAST_NAMES if n.casefold() not in real], len(words) - 1
        )
        return " ".join([first, *surnames])

    def _email(self, text: str) -> str:
        first, last = self.rng.choice(FIRST_NAMES), self.rng.choice(LAST_NAMES)
        return f"{_ascii(first)}.{_ascii(last)}@exemplo.com.br"

    def _address(self, text: str) -> str:
        kind = next(
            (t for t in STREET_TYPES if text.casefold().startswith(t.casefold() + " ")), "Rua"
        )
        return f"{kind} {self.rng.choice(STREETS)}, {self.rng.randint(1, 2999)}"

    def _birth_date(self, text: str) -> str:
        day, month = self.rng.randint(1, 28), self.rng.randint(1, 12)
        year = self.rng.randint(1945, 2008)
        if _WRITTEN_DATE.fullmatch(text):
            return f"{day} de {MONTHS[month - 1]} de {year}"
        if m := _NUMERIC_DATE.fullmatch(text):
            sep, short_year = m.group(2), len(m.group(4)) == 2
            y = f"{year % 100:02d}" if short_year else str(year)
            d = f"{day:02d}" if len(m.group(1)) == 2 else str(day)
            mo = f"{month:02d}" if len(m.group(3)) == 2 else str(month)
            return f"{d}{sep}{mo}{sep}{y}"
        return self._digits_like(text)

    def _chave_pix(self, text: str) -> str:
        # A chave tem a cara do que ela é: e-mail, chave aleatória, CPF ou telefone.
        if "@" in text:
            return self._email(text)
        if _UUID.fullmatch(text):
            return str(uuid.UUID(int=self.rng.getrandbits(128), version=4))
        if cpf.is_valid(text):
            return self._cpf(text)
        return self._digits_like(text)


def _alnum_count(text: str) -> int:
    return sum(c.isalnum() for c in text)
