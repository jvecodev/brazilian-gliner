"""Avaliação no conjunto de teste congelado: previsões → precisão, recall e F1 por rótulo.

Cada baseline grava as previsões num JSONL (um texto por linha) com threshold baixo; o threshold
de verdade é aplicado aqui, depois. Assim um único passe pelo modelo serve para comparar vários
thresholds sem rodar a GPU de novo.

Três jeitos de contar acerto, do mais exigente ao mais frouxo:

- **exato**: mesmo rótulo e mesmas bordas (a métrica principal, como no README);
- **parcial**: mesmo rótulo e pelo menos 1 caractere em comum (borda errada, ex.: pegou "Maria"
  de "Maria Souza");
- **vazamento**: o trecho verdadeiro não foi tocado por NENHUMA previsão, de nenhum rótulo. É o
  que importa para anonimizar: um CPF marcado como `cnh` ainda é mascarado, um CPF ignorado vaza.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from brgliner.labels import ALL_LABELS, BR_IDS, GENERIC, REGEX_ONLY
from brgliner.spans import Span

# Descrições em inglês: os checkpoints da Fastino e da urchade foram treinados com rótulos em
# inglês, e um nome como "titulo_eleitor" não diz nada a um modelo zero-shot. Curtas (≤ 8
# palavras) para também servirem de rótulo no GLiNER v1, que não aceita descrição separada.
DESCRIPTIONS: dict[str, str] = {
    "cpf": "Brazilian CPF individual taxpayer number",
    "cnpj": "Brazilian CNPJ company registration number",
    "rg": "Brazilian RG identity card number",
    "cnh": "Brazilian CNH driver's license number",
    "pis": "Brazilian PIS/PASEP social security number",
    "titulo_eleitor": "Brazilian voter registration card number",
    "cns": "Brazilian CNS national health card number",
    "processo_cnj": "Brazilian court case number",
    "oab": "Brazilian OAB lawyer registration number",
    "placa": "vehicle license plate",
    "renavam": "Brazilian RENAVAM vehicle registration number",
    "chave_pix": "PIX payment key",
    "conta_bancaria": "bank branch and account number",
    "cep": "Brazilian CEP postal code",
    "person": "person name",
    "address": "street address",
    "phone": "phone number",
    "email": "email address",
    "birth_date": "date of birth",
}
assert set(DESCRIPTIONS) == set(ALL_LABELS)

GROUPS: dict[str, tuple[str, ...]] = {"IDs BR": BR_IDS, "genéricos": GENERIC, "todos": ALL_LABELS}


@dataclass(frozen=True, slots=True)
class Example:
    uid: str
    text: str
    spans: tuple[Span, ...]


def load_gold(path: Path) -> list[Example]:
    """O `test.jsonl` (formato gliner2 + `meta.uid`) como exemplos com spans."""
    examples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            spans = tuple(
                sorted(
                    (
                        Span(e["start"], e["end"], label, e["text"])
                        for label, entities in record["output"]["entities"].items()
                        for e in entities
                    ),
                    key=lambda s: (s.start, s.end),
                )
            )
            examples.append(Example(record["meta"]["uid"], record["input"], spans))
    return examples


def write_predictions(path: Path, predictions: dict[str, Sequence[Span]], **meta: object) -> None:
    """Uma linha de cabeçalho (`meta`) e depois uma linha por texto: uid + spans com score."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for uid, spans in predictions.items():
            rows = [[s.start, s.end, s.label, s.text, round(s.score, 4)] for s in spans]
            f.write(json.dumps({"uid": uid, "spans": rows}, ensure_ascii=False) + "\n")


def read_predictions(path: Path) -> tuple[dict, dict[str, list[Span]]]:
    """(meta, {uid: spans}) de um arquivo gravado por `write_predictions`."""
    with path.open(encoding="utf-8") as f:
        meta = json.loads(next(f))["meta"]
        predictions = {}
        for line in f:
            row = json.loads(line)
            predictions[row["uid"]] = [Span(*values) for values in row["spans"]]
    return meta, predictions


def resolve(spans: Iterable[Span], threshold: float) -> list[Span]:
    """Aplica o threshold e tira sobreposições: o score mais alto fica (NER "plano").

    Os modelos podem devolver o mesmo trecho como `cpf` e `cnh`; o teste tem um rótulo por trecho,
    então o sistema também precisa escolher um.
    """
    chosen: list[Span] = []
    kept = (s for s in spans if s.score >= threshold)
    for span in sorted(kept, key=lambda s: (-s.score, s.start)):
        if not any(span.overlaps(other) for other in chosen):
            chosen.append(span)
    return sorted(chosen, key=lambda s: s.start)


def hybrid(
    regex: dict[str, Sequence[Span]], model: dict[str, Sequence[Span]]
) -> dict[str, list[Span]]:
    """Divisão de trabalho da arquitetura final, sem treino: a regex responde pelos IDs
    brasileiros e o modelo pelos rótulos genéricos (nome, endereço, telefone, e-mail, nascimento).

    É a régua mais honesta para o fine-tuning: se o modelo treinado não superar isto, bastaria
    juntar as duas peças prontas. Os spans da regex têm score 1, então passam em qualquer
    threshold e vencem as sobreposições no `resolve`.
    """
    uids = regex.keys() | model.keys()
    return {
        uid: [s for s in regex.get(uid, ()) if s.label in BR_IDS]
        + [s for s in model.get(uid, ()) if s.label in GENERIC]
        for uid in uids
    }


def with_regex_only(
    regex: dict[str, Sequence[Span]], model: dict[str, Sequence[Span]]
) -> dict[str, list[Span]]:
    """O sistema treinado como foi projetado: o modelo responde por tudo, menos pelos rótulos de
    `REGEX_ONLY` (o `processo_cnj`), que ele nunca aprendeu e ficam com a regex.

    Sem isto, o LoRA sozinho perderia todo `processo_cnj` do teste e pareceria pior do que é.
    """
    uids = regex.keys() | model.keys()
    return {
        uid: [s for s in regex.get(uid, ()) if s.label in REGEX_ONLY]
        + [s for s in model.get(uid, ()) if s.label not in REGEX_ONLY]
        for uid in uids
    }


def union(
    regex: dict[str, Sequence[Span]], model: dict[str, Sequence[Span]]
) -> dict[str, list[Span]]:
    """Tudo o que a regex e o modelo acharam. Na sobreposição a regex vence (score 1) e decide o
    rótulo; o que só um dos dois achou entra mesmo assim. Troca precisão por menos vazamento."""
    uids = regex.keys() | model.keys()
    return {uid: [*regex.get(uid, ()), *model.get(uid, ())] for uid in uids}


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: Counts) -> None:
        self.tp, self.fp, self.fn = self.tp + other.tp, self.fp + other.fp, self.fn + other.fn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def _per_label(factory):
    return {label: factory() for label in ALL_LABELS}


@dataclass
class Report:
    """Contagens por rótulo nos modos exato e parcial, e os vazamentos por rótulo."""

    exact: dict[str, Counts] = field(default_factory=lambda: _per_label(Counts))
    partial: dict[str, Counts] = field(default_factory=lambda: _per_label(Counts))
    gold: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ALL_LABELS, 0))
    leaked: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ALL_LABELS, 0))
    errors: list[tuple[str, str, Span]] = field(default_factory=list)  # (uid, "fn"/"fp", span)

    def group(self, mode: str, labels: Sequence[str]) -> Counts:
        """Micro-média: soma as contagens dos rótulos do grupo."""
        total = Counts()
        for label in labels:
            total.add(getattr(self, mode)[label])
        return total

    def leak_rate(self, labels: Sequence[str]) -> float:
        gold = sum(self.gold[lab] for lab in labels)
        return sum(self.leaked[lab] for lab in labels) / gold if gold else 0.0


def _match_partial(gold: Sequence[Span], pred: Sequence[Span]) -> int:
    """Pares (verdadeiro, previsto) de mesmo rótulo que se tocam, cada um usado no máximo 1 vez."""
    used: set[int] = set()
    matched = 0
    for g in gold:
        for i, p in enumerate(pred):
            if i not in used and p.label == g.label and p.overlaps(g):
                used.add(i)
                matched += 1
                break
    return matched


def score(gold: Sequence[Example], predictions: dict[str, Sequence[Span]]) -> Report:
    """Compara as previsões (já resolvidas) com o teste. Texto sem previsão conta como vazio."""
    report = Report()
    for example in gold:
        pred = list(predictions.get(example.uid, ()))
        for label in ALL_LABELS:
            g = [s for s in example.spans if s.label == label]
            p = [s for s in pred if s.label == label]
            g_keys = {(s.start, s.end) for s in g}
            p_keys = {(s.start, s.end) for s in p}
            tp = len(g_keys & p_keys)
            report.exact[label].add(Counts(tp, len(p_keys) - tp, len(g_keys) - tp))
            tp = _match_partial(g, p)
            report.partial[label].add(Counts(tp, len(p) - tp, len(g) - tp))
            report.gold[label] += len(g)
        gold_keys = {(g.start, g.end, g.label) for g in example.spans}
        pred_keys = {(p.start, p.end, p.label) for p in pred}
        for g in example.spans:
            if not any(p.overlaps(g) for p in pred):
                report.leaked[g.label] += 1
            if (g.start, g.end, g.label) not in pred_keys:
                report.errors.append((example.uid, "fn", g))
        for p in pred:
            if (p.start, p.end, p.label) not in gold_keys:
                report.errors.append((example.uid, "fp", p))
    return report
