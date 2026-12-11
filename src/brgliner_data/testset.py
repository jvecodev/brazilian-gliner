"""Conjunto de teste (fase 3): o mais diferente possível do treino, para a nota ser honesta.

O que muda em relação ao treino (decisão 29 e seção "Avaliação" do README):

- **LLM:** `qwen3:8b` (o treino usou o `gemma3:4b`);
- **gêneros de texto e prompt:** outros (`TEST_GENRES`, `build_test_prompt`), sem repetir nenhum
  gênero nem a redação das regras do treino;
- **seeds dos valores:** outro espaço de seeds, então nenhum CPF do teste aparece no treino;
- **textos escritos à mão:** ~50, em `data/test/manual.txt`;
- **nomes por extenso não descartam o texto:** viram sugestão para a revisão. No mundo real o texto
  tem nome solto, e o teste deve ter também;
- **revisão humana de tudo** no Label Studio (`labelstudio.py`).

Os rótulos são escolhidos para que cada um dos 19 apareça em pelo menos ~12 textos: com menos que
isso, o recall por rótulo vira loteria (1 erro em 5 = −20 pontos).
"""

from __future__ import annotations

import json
import random
import re
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from brgliner.labels import ALL_LABELS
from brgliner.regex_only import detect as regex_detect
from brgliner.spans import Span
from brgliner_data import llm
from brgliner_data.generators import ValueGenerator
from brgliner_data.labelstudio import Suggestion
from brgliner_data.negatives import DESCRIPTIONS as NEGATIVE_DESCRIPTIONS
from brgliner_data.placeholders import TemplateError, fill
from brgliner_data.quality import template_problems

Genre = llm.Genre

TEST_GENRES: tuple[Genre, ...] = (
    # formais
    Genre("escritura pública de compra e venda de imóvel", True,
          ("person", "cpf", "rg", "address", "cep", "birth_date", "conta_bancaria")),
    Genre("certidão de intimação lavrada por oficial de justiça", True,
          ("person", "cpf", "processo_cnj", "address", "cep", "oab")),
    Genre("laudo de vistoria veicular", True,
          ("person", "cpf", "cnh", "placa", "renavam", "address", "phone")),
    Genre("encaminhamento de unidade básica de saúde para especialista", True,
          ("person", "cns", "cpf", "birth_date", "phone", "address")),
    Genre("ficha de inscrição em concurso público", True,
          ("person", "cpf", "rg", "titulo_eleitor", "pis", "birth_date", "email", "phone")),
    Genre("contrato de prestação de serviços entre uma empresa e um autônomo", True,
          ("person", "cpf", "cnpj", "conta_bancaria", "chave_pix", "email", "address")),
    Genre("ata de assembleia de condomínio", True,
          ("person", "cpf", "phone", "email", "address", "cnpj", "conta_bancaria")),
    Genre("termo de acordo em reclamação trabalhista", True,
          ("person", "cpf", "pis", "cnpj", "processo_cnj", "oab", "conta_bancaria")),
    # informais
    Genre("áudio transcrito de alguém pedindo ajuda a um parente com um cadastro", False,
          ("person", "cpf", "rg", "birth_date", "phone", "email", "titulo_eleitor")),
    Genre("reclamação publicada num site de reclamações contra uma empresa", False,
          ("person", "cpf", "cnpj", "email", "phone", "address", "cep")),
    Genre("conversa no Telegram combinando a venda de uma moto", False,
          ("person", "phone", "placa", "renavam", "chave_pix", "cnh")),
    Genre("e-mail de uma escola para os pais sobre a matrícula do filho", False,
          ("person", "cpf", "birth_date", "cns", "address", "cep", "email", "phone")),
    Genre("mensagem de um corretor de imóveis para um cliente", False,
          ("person", "cpf", "address", "cep", "chave_pix", "conta_bancaria", "phone")),
    Genre("post numa rede social pedindo ajuda para achar documentos perdidos", False,
          ("person", "cpf", "rg", "cnh", "titulo_eleitor", "phone", "cns")),
    Genre("conversa por chat com um escritório de advocacia sobre o andamento de um processo",
          False, ("person", "processo_cnj", "oab", "cpf", "phone", "email")),
)  # fmt: skip

TEST_NEGATIVE_GENRES: tuple[Genre, ...] = (
    Genre("comunicado interno sobre inventário de equipamentos", True,
          ("NUMERO_SERIE", "CODIGO_BARRAS", "DATA", "PROTOCOLO")),
    Genre("e-mail de cotação de um fornecedor", True, ("PEDIDO", "VALOR", "NOTA_FISCAL", "DATA")),
    Genre("aviso de licitação de uma prefeitura", True, ("SEI", "VALOR", "DATA", "CNAE")),
    Genre("mensagem num grupo de vizinhos sobre uma entrega atrasada", False,
          ("RASTREIO", "PEDIDO", "PROTOCOLO", "DATA", "HORA")),
    Genre("aviso de cobrança da taxa de condomínio", True, ("BOLETO", "VALOR", "DATA", "HORA")),
    Genre("chat com o suporte de uma operadora de internet", False,
          ("PROTOCOLO", "NUMERO_SERIE", "DATA", "HORA", "VALOR")),
)  # fmt: skip

_TRAIN_GENRES = {g.name for g in llm.GENRES + llm.NEGATIVE_GENRES}
assert not _TRAIN_GENRES & {g.name for g in TEST_GENRES + TEST_NEGATIVE_GENRES}
assert set().union(*(g.labels for g in TEST_GENRES)) == set(ALL_LABELS)


def _tone(genre: Genre) -> str:
    return "formal" if genre.formal else "informal, como alguém escreveria de verdade no dia a dia"


def build_test_prompt(genre: Genre, labels: list[str]) -> str:
    """Prompt do teste: mesmo objetivo do treino, redação e estrutura diferentes."""
    markers = "\n".join(f"* {{{label.upper()}_1}} = {llm.DESCRIPTIONS[label]}" for label in labels)
    valid = " ".join(f"{{{label.upper()}_1}}" for label in ALL_LABELS)
    return f"""Redija um(a) {genre.name} fictício(a), em português brasileiro, com linguagem \
{_tone(genre)}.

Os dados pessoais não podem aparecer: no lugar de cada um, coloque um marcador entre chaves, que
depois vamos trocar por um dado fictício. O texto precisa ter estes marcadores:
{markers}

Como usar os marcadores:
- Os únicos que existem são {valid}. Para uma segunda pessoa ou um segundo documento do mesmo tipo,
  aumente o número: {{PERSON_2}}, {{CPF_2}}. O mesmo dado repetido usa o mesmo marcador.
- O marcador ocupa o lugar do dado em si. Assim está certo: "portador do CPF {{CPF_1}}". Assim está
  errado: "informe o seu {{CPF_1}}".
- Deixe espaço ou pontuação entre o marcador e a palavra ao lado.
- Nada de inventar marcador novo. Empresas, cidades, datas comuns, valores e prazos são escritos
  normalmente, por extenso (uma empresa nunca é {{PERSON_1}}).

Escreva de 30 a 150 palavras e entregue apenas o texto, sem título nem observações."""


def build_test_negative_prompt(genre: Genre, names: list[str]) -> str:
    markers = "\n".join(f"* {{{name}_1}} = {NEGATIVE_DESCRIPTIONS[name]}" for name in names)
    return f"""Redija um(a) {genre.name} fictício(a), em português brasileiro, com linguagem \
{_tone(genre)}.

O texto não pode ter nenhum dado pessoal: nada de nome de pessoa (fale "o morador", "a equipe",
"o fornecedor"), CPF, documento, telefone, e-mail ou endereço. Ele deve citar estes números, que
não são pessoais, usando os marcadores entre chaves:
{markers}

Não invente outros marcadores: empresas, cidades e prazos são escritos normalmente.
Escreva de 30 a 150 palavras e entregue apenas o texto, sem título nem observações."""


# --- Geração com cache --------------------------------------------------------------------------


@dataclass
class Item:
    uid: str
    source: str  # "qwen", "qwen_negativo" ou "manual"
    genre: str
    ok: bool
    reason: str = ""
    text: str = ""
    spans: list[list] = field(default_factory=list)  # [[start, end, label], ...] (do placeholder)
    seconds: float = 0.0

    def span_objects(self) -> list[Span]:
        return [Span(s, e, label, self.text[s:e]) for s, e, label in self.spans]


def _seed(seed: int, kind: str, i: int) -> int:
    # "teste:" no início: espaço de seeds disjunto do treino (que usa "<seed>:<fonte>:<i>").
    return zlib.crc32(f"teste:{seed}:{kind}:{i}".encode())


def pick_labels(genre: Genre, counts: Counter[str], rng: random.Random) -> list[str]:
    """De 2 a 4 rótulos do gênero, sempre começando pelo menos visto até agora."""
    pool = sorted(genre.labels, key=lambda label: (counts[label], rng.random()))
    chosen = pool[:1]
    rest = pool[1:]
    rng.shuffle(rest)
    chosen += rest[: rng.randint(1, 3)]
    return chosen


class TestBuilder:
    def __init__(
        self,
        out: Path,
        model: str = "qwen3:8b",
        seed: int = 0,
        log: Callable[[str], None] = print,
        generate: Callable[[str, str, int], llm.LLMOutput] | None = None,
    ) -> None:
        self.out, self.model, self.seed, self.log = out, model, seed, log
        self.generator = ValueGenerator(seed=seed)
        self._generate = generate or (
            lambda model, prompt, seed: llm.generate(model, prompt, seed=seed)
        )

    def _cache_path(self, kind: str) -> Path:
        return self.out / "cache" / f"{kind}.jsonl"

    def _load(self, kind: str) -> list[Item]:
        path = self._cache_path(kind)
        if not path.exists():
            return []
        return [Item(**json.loads(line)) for line in path.read_text().splitlines() if line]

    def accepted(self, kind: str) -> int:
        """Quantos textos aprovados já estão no cache."""
        return sum(item.ok for item in self._load(kind))

    def _attempt(self, kind: str, i: int, counts: Counter[str]) -> Item:
        seed = _seed(self.seed, kind, i)
        rng = random.Random(seed)
        uid = f"{kind}-{i:04d}"
        if kind == "qwen":
            genre = rng.choice(TEST_GENRES)
            prompt = build_test_prompt(genre, pick_labels(genre, counts, rng))
        else:
            genre = rng.choice(TEST_NEGATIVE_GENRES)
            names = rng.sample(genre.labels, min(len(genre.labels), rng.randint(2, 3)))
            prompt = build_test_negative_prompt(genre, names)
        output = self._generate(self.model, prompt, seed)
        self.generator.reseed(seed)
        text = llm.fill_non_sensitive(output.text, self.generator)
        if problems := template_problems(text, self.generator):
            return Item(uid, kind, genre.name, False, problems[0], seconds=output.seconds)
        self.generator.reseed(seed)
        filled = fill(text, self.generator)
        spans = [[s.start, s.end, s.label] for s in filled.spans]
        return Item(uid, kind, genre.name, True, "", filled.text, spans, output.seconds)

    def generate(self, kind: str, target: int) -> list[Item]:
        """Gera até `target` textos aprovados nas checagens automáticas (retoma do cache)."""
        items = self._load(kind)
        counts: Counter[str] = Counter()
        for item in items:
            counts.update({label for _, _, label in item.spans} if item.ok else set())
        accepted = sum(item.ok for item in items)
        path = self._cache_path(kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as cache:
            i = int(items[-1].uid.rsplit("-", 1)[1]) + 1 if items else 0
            limit = i + max(50, 10 * (target - accepted))  # LLM em loop de erro não trava tudo
            while accepted < target and i < limit:
                item = self._attempt(kind, i, counts)
                cache.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
                cache.flush()
                items.append(item)
                if item.ok:
                    accepted += 1
                    counts.update({label for _, _, label in item.spans})
                i += 1
                if i % 10 == 0:
                    self.log(f"[{kind}] {accepted}/{target} aprovados em {len(items)} tentativas")
        self.log(f"[{kind}] pronto: {accepted}/{target} aprovados em {len(items)} tentativas")
        return [item for item in items if item.ok][:target]


# --- Textos escritos à mão ------------------------------------------------------------------------

MANUAL_HEADER = """\
# Textos de teste escritos à mão (~50). Um texto por bloco, blocos separados por uma linha "---".
# Linhas começando com "#" são ignoradas.
#
# Escreva como as pessoas escrevem de verdade: mensagens, e-mails, trechos de documentos,
# anotações. Misture textos com e sem dados pessoais, e inclua casos difíceis: número de pedido
# parecido com CPF, CPF com dígito errado, nome no meio de uma frase longa, documento citado sem
# dizer o tipo ("o número da minha carteira de motorista é…").
#
# NUNCA use dados reais (nem seus). Duas formas de pôr dados fictícios:
#   1. Placeholder, que o script preenche com um valor gerado: {PERSON_1}, {CPF_1}, {PEDIDO_1}…
#      (os mesmos do treino; os de números não pessoais, como {PEDIDO_1}, não viram rótulo);
#   2. Valor inventado por você, escrito direto. Ele chega à revisão como sugestão da regex ou do
#      modelo, e você confere o rótulo no Label Studio.
#
# Exemplo (apague e escreva os seus):
# oi! aqui é a {PERSON_1}, preciso trocar o email do cadastro pro {EMAIL_1}. pedido {PEDIDO_1}
# ---
"""


def read_manual(path: Path) -> list[str]:
    """Blocos de texto do arquivo manual (sem comentários e sem blocos vazios)."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if not line.lstrip().startswith("#")]  # fmt: skip
    blocks = re.split(r"^-{3,}\s*$", "\n".join(lines), flags=re.MULTILINE)
    return [block.strip() for block in blocks if block.strip()]


def manual_items(path: Path, seed: int = 0) -> list[Item]:
    generator = ValueGenerator(seed=seed)
    items = []
    for i, block in enumerate(read_manual(path)):
        uid = f"manual-{i:04d}"
        generator.reseed(_seed(seed, "manual", i))
        try:
            filled = fill(block, generator)
        except TemplateError as error:
            items.append(Item(uid, "manual", "", False, str(error), block))
            continue
        spans = [[s.start, s.end, s.label] for s in filled.spans]
        items.append(Item(uid, "manual", "", True, "", filled.text, spans))
    return items


# --- Sugestões para a revisão ---------------------------------------------------------------------


def suggestions(item: Item, zero_shot: dict[str, list[dict]] | None) -> list[Suggestion]:
    """Pré-anotação de um texto: placeholders (exatos), regex e o modelo base (zero-shot).

    Um span do gerador sempre vence; regex e modelo só entram onde não há nada.
    """
    chosen = [Suggestion(span, "gerador") for span in item.span_objects()]

    def free(span: Span) -> bool:
        return not any(span.overlaps(s.span) for s in chosen)

    for span in regex_detect(item.text):
        if free(span):
            chosen.append(Suggestion(span, "regex"))
    detected = [
        (d["confidence"], Span(d["start"], d["end"], label, d["text"]))
        for label, found in (zero_shot or {}).items()
        for d in found
    ]
    for confidence, span in sorted(detected, key=lambda x: x[0], reverse=True):
        if free(span):
            chosen.append(Suggestion(span, "modelo", confidence))
    return sorted(chosen, key=lambda s: s.span.start)


# --- Contaminação com o treino --------------------------------------------------------------------

_WORD = re.compile(r"\w+")


def shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def train_shingles(path: Path, n: int = 8) -> set[tuple[str, ...]]:
    found: set[tuple[str, ...]] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            found |= shingles(json.loads(line)["input"], n)
    return found


def overlap(text: str, train: set[tuple[str, ...]], n: int = 8) -> float:
    """Fração das sequências de 8 palavras do texto que também aparecem em algum texto do treino."""
    own = shingles(text, n)
    return len(own & train) / len(own) if own else 0.0
