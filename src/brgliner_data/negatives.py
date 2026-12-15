"""Valores que *parecem* dado sensível mas não são: os negativos difíceis.

Um número de pedido com 11 dígitos tem a cara de um CPF; o número de uma nota fiscal
("000.123.456") lembra um CPF sem o DV; um processo administrativo do SEI parece um CNPJ. O modelo
precisa ver esses números **sem rótulo**, em contexto, para aprender que o formato sozinho não
basta (é o outro lado da decisão 14: rótulo pelo contexto).

No texto, eles aparecem como placeholders próprios ({PEDIDO_1}, {NOTA_FISCAL_1}…), que o `fill()`
preenche sem criar span.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from brgliner_data.generators import ValueGenerator

MONTHS = (
    "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
    "setembro", "outubro", "novembro", "dezembro",
)  # fmt: skip


def _d(g: ValueGenerator, n: int) -> str:
    return "".join(g.rng.choice("0123456789") for _ in range(n))


def protocolo(g: ValueGenerator) -> str:
    year = g.rng.randint(2015, 2026)
    return g.rng.choice(
        (f"{year}{_d(g, 7)}", f"PRT-{year}-{_d(g, 6)}", f"{_d(g, 3)}.{_d(g, 3)}.{_d(g, 3)}",
         _d(g, g.rng.randint(10, 14)), f"{year}/{_d(g, 6)}")
    )  # fmt: skip


def pedido(g: ValueGenerator) -> str:
    return g.rng.choice((f"#{_d(g, 7)}", _d(g, 11), f"PED-{_d(g, 8)}", f"{_d(g, 4)}-{_d(g, 6)}"))


def nota_fiscal(g: ValueGenerator) -> str:
    return g.rng.choice((f"{_d(g, 3)}.{_d(g, 3)}.{_d(g, 3)}", _d(g, 9), f"{int(_d(g, 6))}"))


def chave_nfe(g: ValueGenerator) -> str:
    digits = _d(g, 44)
    return " ".join(digits[i : i + 4] for i in range(0, 44, 4)) if g.rng.random() < 0.7 else digits


def rastreio(g: ValueGenerator) -> str:
    letters = "".join(g.rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(2))
    return f"{letters}{_d(g, 9)}BR"


def boleto(g: ValueGenerator) -> str:
    return (
        f"{_d(g, 5)}.{_d(g, 5)} {_d(g, 5)}.{_d(g, 6)} {_d(g, 5)}.{_d(g, 6)} {_d(g, 1)} {_d(g, 14)}"
    )


def valor(g: ValueGenerator) -> str:
    reais = f"{g.rng.randint(5, 250_000):,}".replace(",", ".")
    return f"R$ {reais},{g.rng.choice(('00', '00', '50', '90', '99'))}"


# Datas que não são nascimento, com anos de qualquer época. Na v1 eram só 2015-2026: como quase
# toda data antiga do treino era nascimento, o modelo aprendeu "ano antigo = nascimento" e marcava
# "vistoria em 20/05/1948" como `birth_date`. Com o ano espalhado, só o contexto separa as duas.
DATE_YEARS = (1930, 2026)


def data(g: ValueGenerator) -> str:
    day, month, year = g.rng.randint(1, 28), g.rng.randint(1, 12), g.rng.randint(*DATE_YEARS)
    if g.rng.random() < 0.65:
        return f"{day:02d}/{month:02d}/{year}"
    return f"{day} de {MONTHS[month - 1]} de {year}"


def hora(g: ValueGenerator) -> str:
    h, m = g.rng.randint(7, 22), g.rng.choice((0, 15, 30, 45))
    return g.rng.choice((f"{h}h{m:02d}" if m else f"{h}h", f"{h:02d}:{m:02d}"))


def cnae(g: ValueGenerator) -> str:
    return f"{_d(g, 4)}-{_d(g, 1)}/{_d(g, 2)}"


def sei(g: ValueGenerator) -> str:
    """Processo administrativo (SEI): 23000.012345/2024-11, parece CNPJ mas não é."""
    return f"{_d(g, 5)}.{_d(g, 6)}/{g.rng.randint(2015, 2026)}-{_d(g, 2)}"


def codigo_barras(g: ValueGenerator) -> str:
    return "789" + _d(g, 10)  # EAN-13 de produto brasileiro


def numero_serie(g: ValueGenerator) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
    return "-".join("".join(g.rng.choice(alphabet) for _ in range(5)) for _ in range(3))


NEGATIVES: dict[str, Callable[[ValueGenerator], str]] = {
    "PROTOCOLO": protocolo,
    "PEDIDO": pedido,
    "NOTA_FISCAL": nota_fiscal,
    "CHAVE_NFE": chave_nfe,
    "RASTREIO": rastreio,
    "BOLETO": boleto,
    "VALOR": valor,
    "DATA": data,
    "HORA": hora,
    "CNAE": cnae,
    "SEI": sei,
    "CODIGO_BARRAS": codigo_barras,
    "NUMERO_SERIE": numero_serie,
}
"""Nome do placeholder → gerador. Nenhum deles vira entidade."""

DESCRIPTIONS: dict[str, str] = {
    "PROTOCOLO": "número de protocolo de atendimento",
    "PEDIDO": "número de pedido de uma compra",
    "NOTA_FISCAL": "número de nota fiscal",
    "CHAVE_NFE": "chave de acesso de uma NF-e",
    "RASTREIO": "código de rastreio dos Correios",
    "BOLETO": "linha digitável de um boleto",
    "VALOR": "valor em reais",
    "DATA": "uma data qualquer (que não seja data de nascimento)",
    "HORA": "um horário",
    "CNAE": "código CNAE de atividade econômica",
    "SEI": "número de processo administrativo (SEI)",
    "CODIGO_BARRAS": "código de barras de um produto",
    "NUMERO_SERIE": "número de série de um equipamento",
}
assert set(DESCRIPTIONS) == set(NEGATIVES)
