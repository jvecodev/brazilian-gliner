"""LeNER-Br (licença MIT): decisões judiciais reais, com entidades anotadas (PESSOA, LOCAL…).

São pessoas reais, então nada do texto original que identifique alguém fica (decisão 18):

- todo span PESSOA vira {PERSON_k} (o mesmo nome vira o mesmo k);
- LOCAL vira {ADDRESS_k} se parecer logradouro, senão uma cidade qualquer (lugares públicos
  como "Brasil" ou "Minas Gerais" ficam);
- números de processo reais viram {PROCESSO_CNJ_k};
- nomes que o corpus não anotou são pegos depois, pelo filtro de nomes (o texto é descartado).

Do corpus aproveitamos a estrutura e o vocabulário jurídico. Em ~70% das frases com pessoa,
injetamos um trecho de qualificação logo depois do primeiro nome ("inscrito no CPF sob o nº
{CPF_1}"), para o jargão jurídico vir acompanhado de documentos.
"""

from __future__ import annotations

import random
import re
import urllib.request
from collections.abc import Iterator
from pathlib import Path

from brgliner.patterns import find_candidates
from brgliner_data.llm import CITIES
from brgliner_data.placeholders import gender_hint
from brgliner_data.templates import QUALIFICATION_DOCS, Template, inflect

URL = "https://raw.githubusercontent.com/peluz/lener-br/master/leNER-Br/{split}/{split}.conll"
SPLITS = ("train", "dev", "test")
DEFAULT_DIR = Path("data/raw/lener")

PUBLIC_PLACES = {
    "brasil", "república federativa do brasil", "distrito federal", "são paulo", "rio de janeiro",
    "minas gerais", "bahia", "paraná", "rio grande do sul", "santa catarina", "goiás", "pernambuco",
    "ceará", "pará", "amazonas", "maranhão", "espírito santo", "mato grosso", "mato grosso do sul",
    "brasília", "belo horizonte", "porto alegre", "curitiba", "salvador", "recife", "fortaleza",
}  # fmt: skip
STREET_PREFIX = re.compile(r"^(rua|r\.|avenida|av\.?|travessa|alameda|praça|rodovia|estrada)\b",
                           re.IGNORECASE)  # fmt: skip
INJECT_DOCS = ("cpf", "rg", "cnh", "pis")
INJECT_RATE = 0.7
# Magistrados não aparecem com documentos numa decisão: depois desses cargos, não injetamos.
MAGISTRATE = re.compile(
    r"(relator|ministr|desembargador|des\.|juiz|juíza|presidente|procurador|promotor)\w*\W*"
    r"(\w+\W+){0,2}$",
    re.IGNORECASE,
)

_NO_SPACE_BEFORE = re.compile(r"^[.,;:!?)\]}%º°ª]")
_NO_SPACE_AFTER = re.compile(r"[(\[{]$")


def download(dest: Path = DEFAULT_DIR) -> list[Path]:
    """Baixa os arquivos CoNLL (uma vez só; depois usa o que já está em `dest`)."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in SPLITS:
        path = dest / f"{split}.conll"
        if not path.exists():
            urllib.request.urlretrieve(URL.format(split=split), path)  # noqa: S310 (URL fixa)
        paths.append(path)
    return paths


Sentence = list[tuple[str, str]]  # [(token, tag BIO)]


def read_conll(path: Path) -> Iterator[Sentence]:
    """Frases do arquivo CoNLL: 'token TAG' por linha, linha em branco separa frases."""
    sentence: Sentence = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            sentence.append((parts[0], parts[-1]))
        elif sentence:
            yield sentence
            sentence = []
    if sentence:
        yield sentence


def _chunks(sentence: Sentence) -> list[tuple[str | None, list[str]]]:
    """Agrupa tokens BIO: [(tipo da entidade ou None, tokens)]."""
    chunks: list[tuple[str | None, list[str]]] = []
    for token, tag in sentence:
        kind = tag[2:] if tag != "O" else None
        if tag.startswith("I-") and chunks and chunks[-1][0] == kind:
            chunks[-1][1].append(token)
        else:
            chunks.append((kind, [token]))
    return chunks


def _join(pieces: list[str]) -> str:
    """Junta tokens tirando espaços antes de pontuação: 'art . 5º ,' → 'art. 5º,'."""
    text = ""
    for piece in pieces:
        if text and not _NO_SPACE_BEFORE.match(piece) and not _NO_SPACE_AFTER.search(text):
            text += " "
        text += piece
    return text


def to_template(sentence: Sentence, rng: random.Random) -> Template | None:
    """Frase do LeNER-Br → template com placeholders, ou None se não servir."""
    names: dict[str, int] = {}
    n_addresses = 0
    pieces: list[str] = []
    for kind, tokens in _chunks(sentence):
        surface = _join(tokens)
        if kind == "PESSOA":
            k = names.setdefault(surface.lower(), len(names) + 1)
            pieces.append(f"{{PERSON_{k}}}")
        elif kind == "LOCAL" and STREET_PREFIX.match(surface):
            n_addresses += 1
            pieces.append(f"{{ADDRESS_{n_addresses}}}")
        elif kind == "LOCAL" and surface.lower() not in PUBLIC_PLACES:
            pieces.append(rng.choice(CITIES))
        else:
            pieces.extend(tokens)
    text = _join(pieces)

    n_words = len(text.split())
    if not 8 <= n_words <= 120 or "{" in text.replace("{PERSON_", "").replace("{ADDRESS_", ""):
        return None

    # Números de processo reais saem; qualquer outro número com cara de documento descarta a frase.
    for k, candidate in enumerate(reversed(find_candidates(text)), start=1):
        if "processo_cnj" not in candidate.labels:
            return None
        text = f"{text[: candidate.start]}{{PROCESSO_CNJ_{k}}}{text[candidate.end :]}"

    genders: dict[str, str] = {}
    first = text.find("{PERSON_1}")
    if first >= 0 and rng.random() < INJECT_RATE and not MAGISTRATE.search(text[:first]):
        gender = gender_hint(text[:first]) or rng.choice("mf")
        genders["PERSON_1"] = gender
        docs = rng.sample(INJECT_DOCS, rng.choice((1, 1, 2)))
        snippet = ", ".join(inflect(rng.choice(QUALIFICATION_DOCS[doc]), gender) for doc in docs)
        end = first + len("{PERSON_1}")
        text = f"{text[:end]}, {snippet},{text[end:]}".replace(",,", ",")
    family = "lener" if names else "lener negativo"
    return Template(text, genders, family)


def templates(rng: random.Random, dest: Path = DEFAULT_DIR) -> Iterator[Template]:
    """Todas as frases aproveitáveis do corpus, embaralhadas, como templates."""
    sentences = [s for path in download(dest) for s in read_conll(path)]
    rng.shuffle(sentences)
    for sentence in sentences:
        if (template := to_template(sentence, rng)) is not None:
            yield template
