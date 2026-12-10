"""Ida e volta com o Label Studio: tarefas pré-anotadas → revisão humana → JSONL de teste.

Detalhe que pega muita gente: o Label Studio roda no navegador, e o JavaScript conta posições em
unidades UTF-16. Para letras com acento dá no mesmo que o Python, mas um emoji ("😅") ocupa 2
posições no JS e 1 no Python. Por isso todo offset passa por `py_to_js` / `js_to_py`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from brgliner.labels import ALL_LABELS, BR_IDS
from brgliner.spans import Span
from brgliner_data.records import alignment_problems, to_record

FROM_NAME, TO_NAME = "rotulo", "texto"
DISCARD = "descartar"

# Documentos em tons de azul/verde, PII genérica em tons quentes: dá para bater o olho.
_ID_COLORS = ("#1f77b4", "#2ca02c", "#17becf", "#9467bd", "#3a6ea5", "#008b8b", "#4682b4")
_GENERIC_COLORS = ("#d62728", "#ff7f0e", "#e377c2", "#bcbd22", "#8c564b")


def config_xml() -> str:
    """Configuração do projeto (Settings → Labeling Interface → Code)."""
    labels = []
    for i, label in enumerate(ALL_LABELS):
        palette = _ID_COLORS if label in BR_IDS else _GENERIC_COLORS
        labels.append(f'    <Label value="{label}" background="{palette[i % len(palette)]}"/>')
    return "\n".join(
        [
            "<View>",
            f'  <Labels name="{FROM_NAME}" toName="{TO_NAME}">',
            *labels,
            "  </Labels>",
            f'  <Text name="{TO_NAME}" value="$text"/>',
            '  <Header value="Texto ruim (sem sentido, repetido, dado real)? Marque:"/>',
            f'  <Choices name="qualidade" toName="{TO_NAME}" choice="single">',
            f'    <Choice value="{DISCARD}"/>',
            "  </Choices>",
            "</View>",
        ]
    )


def py_to_js(text: str, index: int) -> int:
    """Posição em code points (Python) → posição em unidades UTF-16 (JavaScript)."""
    return len(text[:index].encode("utf-16-le")) // 2


def js_to_py(text: str, index: int) -> int:
    """Posição em unidades UTF-16 (JavaScript) → posição em code points (Python)."""
    units = 0
    for i, char in enumerate(text):
        if units >= index:
            return i
        units += 2 if ord(char) > 0xFFFF else 1
    return len(text)


@dataclass
class Suggestion:
    span: Span
    origin: str  # "gerador" (exato, veio do placeholder), "regex" ou "modelo"
    score: float = 1.0


def to_task(uid: str, text: str, suggestions: Iterable[Suggestion], **meta: str) -> dict:
    """Uma tarefa do Label Studio com as sugestões como pré-anotação (`predictions`)."""
    result = []
    for k, s in enumerate(sorted(suggestions, key=lambda s: s.span.start)):
        result.append(
            {
                "id": f"{uid}-{k}",
                "from_name": FROM_NAME,
                "to_name": TO_NAME,
                "type": "labels",
                "score": round(s.score, 3),
                "meta": {"text": [s.origin]},
                "value": {
                    "start": py_to_js(text, s.span.start),
                    "end": py_to_js(text, s.span.end),
                    "text": s.span.text,
                    "labels": [s.span.label],
                },
            }
        )
    return {
        "data": {"text": text, "uid": uid, **meta},
        "predictions": [{"model_version": "pre-anotacao", "result": result}],
    }


@dataclass
class Reviewed:
    """O que voltou do Label Studio para uma tarefa."""

    uid: str
    status: str  # "ok", "descartado" ou "sem revisão"
    record: dict | None = None
    problems: list[str] = field(default_factory=list)


def from_export(task: dict) -> Reviewed:
    """Uma tarefa do export JSON do Label Studio → registro de teste (com todos os 19 rótulos)."""
    text, uid = task["data"]["text"], task["data"].get("uid", str(task.get("id")))
    annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not annotations:
        return Reviewed(uid, "sem revisão")
    latest = max(annotations, key=lambda a: a.get("updated_at") or a.get("created_at") or "")

    spans: list[Span] = []
    problems: list[str] = []
    for item in latest["result"]:
        if item.get("type") == "choices" and DISCARD in item["value"].get("choices", []):
            return Reviewed(uid, "descartado")
        if item.get("type") != "labels":
            continue
        value = item["value"]
        start, end = js_to_py(text, value["start"]), js_to_py(text, value["end"])
        for label in value["labels"]:
            spans.append(Span(start, end, label, text[start:end]))
        if text[start:end] != text[start:end].strip():
            problems.append(f"{value['labels'][0]} {text[start:end]!r} tem espaço na ponta")

    spans.sort(key=lambda s: (s.start, s.end))
    for a, b in zip(spans, spans[1:], strict=False):
        if a.overlaps(b):
            problems.append(f"sobreposição: {a.label} {a.text!r} × {b.label} {b.text!r}")
    model_spans = [s for s in spans if s.label != "processo_cnj"]
    problems += alignment_problems(text, model_spans)

    record = to_record(text, spans, labels=ALL_LABELS)
    record["meta"] = {k: v for k, v in task["data"].items() if k != "text"}
    return Reviewed(uid, "ok", record, problems)
