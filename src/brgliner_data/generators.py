"""Geradores de valores sintéticos por rótulo.

Cada chamada a `ValueGenerator.generate(label)` devolve um valor novo, com variação de formato
(o mesmo CPF pode sair como 123.456.789-09, 12345678909 ou 123 456 789 09). Nos rótulos com DV,
~10% dos valores saem **corrompidos de propósito** (um dígito trocado, dois invertidos ou um
faltando) e continuam com o mesmo rótulo: o modelo tem que reconhecer o documento pelo contexto,
não pelo DV (decisões 14 e 21 do README).

Tudo deriva de uma seed: a mesma seed gera exatamente os mesmos valores.
"""

from __future__ import annotations

import random
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from faker import Faker

from brgliner.labels import MAX_SPAN_WORDS
from brgliner.validators import VALIDATORS, cnh, cnpj, cns, cpf, pis, processo_cnj, renavam
from brgliner.validators import titulo_eleitor as titulo
from brgliner_data.negatives import MONTHS, NEGATIVES
from brgliner_data.records import word_count

UFS = (
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA",
    "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO",
)  # fmt: skip
DDDS = (  # DDDs que existem de fato
    "11", "12", "13", "14", "15", "16", "17", "18", "19", "21", "22", "24", "27", "28",
    "31", "32", "33", "34", "35", "37", "38", "41", "42", "43", "44", "45", "46", "47",
    "48", "49", "51", "53", "54", "55", "61", "62", "63", "64", "65", "66", "67", "68",
    "69", "71", "73", "74", "75", "77", "79", "81", "82", "83", "84", "85", "86", "87",
    "88", "89", "91", "92", "93", "94", "95", "96", "97", "98", "99",
)  # fmt: skip
STREET_TYPES = {"Rua": 10, "Avenida": 5, "Travessa": 2, "Alameda": 1, "Praça": 1, "Estrada": 1,
                "Rodovia": 1, "R.": 2, "Av.": 2}  # fmt: skip
STREET_NAMES = (
    "das Flores", "XV de Novembro", "Sete de Setembro", "Tiradentes", "São João", "Brasil",
    "das Palmeiras", "dos Andradas", "Santos Dumont", "Getúlio Vargas", "Dom Pedro II",
    "Marechal Deodoro", "da Liberdade", "Rui Barbosa", "Castro Alves", "dos Ipês",
)  # fmt: skip
EMAIL_DOMAINS = ("gmail.com", "hotmail.com", "outlook.com", "yahoo.com.br", "uol.com.br",
                 "bol.com.br", "terra.com.br", "icloud.com")  # fmt: skip


@dataclass(frozen=True, slots=True)
class Value:
    text: str
    corrupted: bool = False


class ValueGenerator:
    """Gera valores para os rótulos de `brgliner.labels.ALL_LABELS`."""

    def __init__(self, seed: int = 0, corrupt_rate: float = 0.10) -> None:
        self.rng = random.Random(seed)
        self.fake = Faker("pt_BR")
        self.fake.seed_instance(seed)
        self.corrupt_rate = corrupt_rate
        self._makers: dict[str, Callable[[], str]] = {
            "cpf": self.cpf,
            "cnpj": self.cnpj,
            "rg": self.rg,
            "cnh": self.cnh,
            "pis": self.pis,
            "titulo_eleitor": self.titulo_eleitor,
            "cns": self.cns,
            "processo_cnj": self.processo_cnj,
            "oab": self.oab,
            "placa": self.placa,
            "renavam": self.renavam,
            "chave_pix": self.chave_pix,
            "conta_bancaria": self.conta_bancaria,
            "cep": self.cep,
            "person": self.person,
            "address": self.address,
            "phone": self.phone,
            "email": self.email,
            "birth_date": self.birth_date,
        }

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self._makers)

    def reseed(self, seed: int) -> None:
        """Recomeça a sequência: o exemplo nº i do dataset usa sempre a mesma seed, então dá para
        interromper e retomar a geração sem mudar os exemplos já feitos."""
        self.rng.seed(seed)
        self.fake.seed_instance(seed)

    def generate(self, label: str, *, gender: str | None = None) -> Value:
        """Um valor para `label`; nos rótulos com DV, às vezes corrompido de propósito.

        `gender` ("f" ou "m") só vale para `person`: o texto pode exigir concordância
        ("brasileira, casada, portadora…", "da Maria").
        """
        if label not in self._makers:
            raise KeyError(f"rótulo desconhecido: {label!r}")
        text = self.person(gender) if label == "person" else self._makers[label]()
        if label in VALIDATORS and self.rng.random() < self.corrupt_rate:
            return Value(self.corrupt(label, text), corrupted=True)
        return Value(text)

    def generate_negative(self, name: str) -> str:
        """Valor para um placeholder negativo ({PEDIDO_1}, {NOTA_FISCAL_1}…); nunca é entidade."""
        return NEGATIVES[name](self)

    # --- Ferramentas ---------------------------------------------------------------------------

    def _digits(self, n: int) -> str:
        while True:
            digits = "".join(self.rng.choice("0123456789") for _ in range(n))
            if len(set(digits)) > 1:  # "111111111" não vira documento válido
                return digits

    def _choose(self, weighted: dict[str, int]) -> str:
        return self.rng.choices(list(weighted), weights=list(weighted.values()))[0]

    @staticmethod
    def _mask(chars: str, pattern: str) -> str:
        """Encaixa `chars` nos '#' de `pattern`: ('12345678909', '###.###.###-##')."""
        it = iter(chars)
        out = "".join(next(it) if p == "#" else p for p in pattern)
        assert next(it, None) is None, "máscara menor que o valor"
        return out

    def corrupt(self, label: str, text: str) -> str:
        """Estraga o DV de `text` com um erro de digitação plausível, mantendo a máscara."""
        is_valid = VALIDATORS[label]
        for _ in range(20):
            positions = [i for i, c in enumerate(text) if c.isdigit()]
            chars = list(text)
            kind = self._choose({"troca": 5, "inverte": 3, "apaga": 2})
            i = self.rng.choice(positions[:-1])
            if kind == "troca":
                chars[i] = self.rng.choice([d for d in "0123456789" if d != chars[i]])
            elif kind == "inverte":
                j = positions[positions.index(i) + 1]
                chars[i], chars[j] = chars[j], chars[i]
            else:
                del chars[i]
            candidate = "".join(chars)
            if candidate != text and not is_valid(candidate):
                return candidate
        raise RuntimeError(f"não consegui corromper {text!r}")  # pragma: no cover

    # --- Identificadores brasileiros -----------------------------------------------------------

    def cpf(self) -> str:
        base = self._digits(9)
        full = base + cpf.check_digits(base)
        return self._mask(
            full, self._choose({"###.###.###-##": 6, "#" * 11: 3, "### ### ### ##": 1})
        )

    def cnpj(self) -> str:
        if self.rng.random() < 0.15:  # CNPJ alfanumérico (IN RFB 2.229/2024)
            alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            base = "".join(self.rng.choice(alphabet) for _ in range(12))
        else:  # raiz de 8 dígitos + filial (quase sempre 0001, a matriz)
            branch = "0001" if self.rng.random() < 0.8 else f"{self.rng.randint(2, 99):04d}"
            base = self._digits(8) + branch
        full = base + cnpj.check_digits(base)
        return self._mask(full, self._choose({"##.###.###/####-##": 7, "#" * 14: 3}))

    def rg(self) -> str:
        # Não há padrão nacional: cada estado tem o seu. Sem DV a conferir.
        dv = "X" if self.rng.random() < 0.05 else self.rng.choice("0123456789")
        digits = self._digits(8)
        style = self._choose({"sp": 4, "curto": 2, "puro": 3, "mg": 1})
        if style == "sp":
            return f"{digits[:2]}.{digits[2:5]}.{digits[5:8]}-{dv}"
        if style == "curto":
            return f"{digits[0]}.{digits[1:4]}.{digits[4:7]}"
        if style == "mg":
            return f"MG-{digits[:2]}.{digits[2:5]}.{digits[5:8]}"
        return digits[: self.rng.randint(7, 8)] + (dv if self.rng.random() < 0.5 else "")

    def cnh(self) -> str:
        base = self._digits(9)
        full = base + cnh.check_digits(base)
        return self._mask(full, self._choose({"#" * 11: 8, "### ### ### ##": 2}))

    def pis(self) -> str:
        base = self._digits(10)
        full = base + pis.check_digits(base)
        return self._mask(full, self._choose({"###.#####.##-#": 6, "#" * 11: 4}))

    def titulo_eleitor(self) -> str:
        base = self._digits(8) + f"{self.rng.randint(1, 28):02d}"
        full = base + titulo.check_digits(base)
        return self._mask(full, self._choose({"#### #### ####": 6, "#" * 12: 4}))

    def cns(self) -> str:
        if self.rng.random() < 0.7:  # definitivo: começa com 1 ou 2
            base = self.rng.choice("12") + self._digits(10)
            full = base + cns.check_digits(base)
        else:  # provisório: começa com 7, 8 ou 9; o último dígito zera a soma módulo 11
            while True:
                head = self.rng.choice("789") + self._digits(13)
                total = sum(int(d) * w for d, w in zip(head, range(15, 1, -1), strict=True))
                last = -total % 11
                if last < 10:
                    full = head + str(last)
                    break
        return self._mask(full, self._choose({"### #### #### ####": 6, "#" * 15: 4}))

    def processo_cnj(self) -> str:
        sequential = self._digits(7)
        year = str(self.rng.randint(1995, 2026))
        segment = self._choose({"8": 6, "5": 2, "4": 1, "1": 1})  # estadual, trabalho, federal…
        court = f"{self.rng.randint(1, 27):02d}"
        origin = f"{self.rng.randint(1, 9999):04d}"
        rest = year + segment + court + origin
        full = sequential + processo_cnj.check_digits(sequential + rest) + rest
        return self._mask(full, self._choose({"#######-##.####.#.##.####": 9, "#" * 20: 1}))

    def oab(self) -> str:
        uf = self.rng.choice(UFS)
        number = str(self.rng.randint(1000, 499_999))
        dotted = f"{int(number):,}".replace(",", ".")
        style = self._choose({"barra": 5, "nº": 2, "hífen": 1, "depois": 2})
        if style == "barra":
            return f"OAB/{uf} {dotted}"
        if style == "nº":
            return f"OAB/{uf} nº {number}"
        if style == "hífen":
            return f"OAB-{uf} {number}"
        return f"OAB {dotted}/{uf}"

    def placa(self) -> str:
        letters = "".join(self.rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(3))
        d = self._digits(4)
        style = self._choose({"mercosul": 6, "antiga": 3, "antiga_sem_hífen": 1})
        if style == "mercosul":
            return f"{letters}{d[0]}{self.rng.choice('ABCDEFGHIJ')}{d[2:]}"
        return f"{letters}-{d}" if style == "antiga" else f"{letters}{d}"

    def renavam(self) -> str:
        # Os RENAVAMs antigos tinham 9 dígitos e hoje aparecem com zeros à esquerda.
        base = ("00" + self._digits(8)) if self.rng.random() < 0.3 else self._digits(10)
        full = base + renavam.check_digits(base)
        return self._mask(full, self._choose({"#" * 11: 8, "##########-#": 2}))

    def chave_pix(self) -> str:
        # A chave pode ser aleatória (UUID) ou um CPF, e-mail ou telefone: o rótulo vem do
        # contexto ("minha chave pix é…"), não do formato.
        kind = self._choose({"aleatória": 4, "cpf": 2, "email": 2, "phone": 2})
        if kind == "aleatória":
            return str(uuid.UUID(int=self.rng.getrandbits(128), version=4))
        return {"cpf": self.cpf, "email": self.email, "phone": self.phone}[kind]()

    def conta_bancaria(self) -> str:
        agency = self._digits(4) + (f"-{self.rng.randint(0, 9)}" if self.rng.random() < 0.2 else "")
        dv = "X" if self.rng.random() < 0.05 else str(self.rng.randint(0, 9))
        account = f"{self._digits(self.rng.randint(4, 8))}-{dv}"
        return self._choose(
            {
                f"ag. {agency} c/c {account}": 3,
                f"agência {agency}, conta {account}": 3,
                f"agência {agency}, conta corrente {account}": 2,
                f"Ag: {agency} / CC: {account}": 2,
            }
        )

    def cep(self) -> str:
        digits = f"{self.rng.randint(1000, 99999):05d}{self.rng.randint(0, 999):03d}"
        return self._mask(digits, self._choose({"#####-###": 7, "##.###-###": 1, "#" * 8: 2}))

    # --- PII genérica --------------------------------------------------------------------------

    def _last_name(self) -> str:
        return self.fake.last_name()

    def person(self, gender: str | None = None) -> str:
        # Gênero sorteado uma vez: prenome composto combina ("Maria Clara", nunca "Heitor Sara").
        if gender is None:
            gender = "f" if self.rng.random() < 0.5 else "m"
        first_name = self.fake.first_name_female if gender == "f" else self.fake.first_name_male
        first = first_name()
        if " " not in first and self.rng.random() < 0.2:  # o Faker já traz "João Vitor" pronto
            second = first_name()
            if " " not in second and second != first:  # nem "Pedro Pedro", nem 3 prenomes
                first += " " + second
        n_surnames = self.rng.choice((1, 2, 2))
        surnames: list[str] = []
        while len(surnames) < n_surnames:
            surname = self._last_name()
            # compara sem a partícula: nem "Rocha Rocha", nem "Rocha da Rocha"
            if surname.split()[-1] not in {s.split()[-1] for s in surnames}:
                surnames.append(surname)
        name = f"{first} {' '.join(surnames)}"
        return name.upper() if self.rng.random() < 0.08 else name  # documentos formais

    def address(self) -> str:
        """Logradouro + número (+ complemento), no máximo 8 palavras (decisão 11)."""
        while True:
            address = self._address()
            if word_count(address) <= MAX_SPAN_WORDS:
                return address

    def _address(self) -> str:
        street_type = self._choose(STREET_TYPES)
        name = self._choose(
            {
                self.rng.choice(STREET_NAMES): 4,
                self._last_name(): 3,
                f"{self.fake.first_name()} {self._last_name()}": 3,
            }
        )
        number = "s/n" if self.rng.random() < 0.03 else str(self.rng.randint(1, 4999))
        street = f"{street_type} {name}"
        return self._choose(
            {
                f"{street}, {number}": 6,
                f"{street}, nº {number}": 3,
                f"{street} {number}": 1,
                f"{street}, {number}, apto {self.rng.randint(11, 304)}": 2,
                f"{street}, {number} - casa {self.rng.randint(1, 5)}": 1,
            }
        )

    def phone(self) -> str:
        ddd = self.rng.choice(DDDS)
        if self.rng.random() < 0.75:  # celular: 9 + 8 dígitos
            number = "9" + self._digits(8)
            local = f"{number[:5]}-{number[5:]}"
        else:  # fixo: começa com 2 a 5
            number = self.rng.choice("2345") + self._digits(7)
            local = f"{number[:4]}-{number[4:]}"
        return self._choose(
            {
                f"({ddd}) {local}": 5,
                f"{ddd} {local}": 2,
                f"+55 {ddd} {local}": 1,
                f"+55 ({ddd}) {local}": 1,
                f"{ddd}{number}": 1,
                local: 1,
            }
        )

    def email(self) -> str:
        first = ascii_fold(self.fake.first_name()).lower()
        last = ascii_fold(self._last_name().split()[-1]).lower()
        user = self._choose(
            {
                f"{first}.{last}": 4,
                f"{first}{last}": 2,
                f"{first}_{last}": 1,
                f"{first}{self.rng.randint(1, 99)}": 2,
                f"{first[0]}{last}": 1,
            }
        )
        if self.rng.random() < 0.25:  # e-mail corporativo
            domain = f"{ascii_fold(self._last_name().split()[-1]).lower()}.com.br"
        else:
            domain = self.rng.choice(EMAIL_DOMAINS)
        return f"{user}@{domain}"

    def birth_date(self) -> str:
        date = self.fake.date_of_birth(minimum_age=0, maximum_age=95)
        return self._choose(
            {
                f"{date:%d/%m/%Y}": 6,
                f"{date.day} de {MONTHS[date.month - 1]} de {date.year}": 3,
                f"{date:%d.%m.%Y}": 1,
            }
        )


def ascii_fold(text: str) -> str:
    """'Conceição' → 'Conceicao' (e-mails não têm acento)."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(c for c in normalized if c.isascii() and c.isalnum())
