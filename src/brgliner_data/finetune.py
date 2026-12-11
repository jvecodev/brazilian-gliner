"""Peças do fine-tuning LoRA (fase 5) que não dependem de GPU: dados e métrica de validação.

O treino em si fica em `scripts/train_lora.py`; aqui fica o que dá para testar no CI.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from brgliner.labels import MODEL_LABELS
from brgliner.spans import Span
from brgliner_data.evaluation import DESCRIPTIONS, GROUPS, Example, resolve, score


def entity_types(prompts: str, labels: Sequence[str] = MODEL_LABELS) -> list[str] | dict[str, str]:
    """O que o modelo recebe como esquema: só os nomes, ou {nome: descrição em inglês}.

    Tem de ser IGUAL no treino e na inferência: a fase 4 mostrou que trocar o prompt muda a nota.
    """
    if prompts == "rotulo":
        return list(labels)
    if prompts == "descricao":
        return {label: DESCRIPTIONS[label] for label in labels}
    raise ValueError(f"prompts desconhecido: {prompts!r}")


def load_records(path: Path, prompts: str) -> list[dict]:
    """Registros gliner2 do JSONL; no modo `descricao`, cada um ganha `entity_descriptions`.

    Assim o dataset da fase 2 não precisa ser regerado: a descrição entra na hora do treino.
    """
    descriptions = entity_types(prompts)
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if isinstance(descriptions, dict):
                labels = record["output"]["entities"]
                record["output"]["entity_descriptions"] = {
                    label: descriptions[label] for label in labels if label in descriptions
                }
            records.append(record)
    return records


def examples_from_records(records: Sequence[dict]) -> list[Example]:
    """Registros (sem `meta.uid`, como os de validação) como exemplos numerados."""
    examples = []
    for i, record in enumerate(records):
        spans = sorted(
            (
                Span(e["start"], e["end"], label, e["text"])
                for label, entities in record["output"]["entities"].items()
                for e in entities
            ),
            key=lambda s: (s.start, s.end),
        )
        uid = record.get("meta", {}).get("uid", str(i))
        examples.append(Example(uid, record["input"], tuple(spans)))
    return examples


def predictions_from_results(
    examples: Sequence[Example], results: Sequence[dict]
) -> dict[str, list[Span]]:
    """Saída de `batch_extract_entities(include_spans, include_confidence)` como spans."""
    return {
        ex.uid: [
            Span(e["start"], e["end"], label, e["text"], e["confidence"])
            for label, entities in result["entities"].items()
            for e in entities
        ]
        for ex, result in zip(examples, results, strict=True)
    }


def validation_metrics(
    examples: Sequence[Example], predictions: dict[str, Sequence[Span]], threshold: float = 0.5
) -> dict[str, float]:
    """Métricas exatas da validação, com as chaves que o trainer da gliner2 registra.

    `eval_f1` escolhe o melhor checkpoint: a mesma métrica que vale no teste, e não a loss (que
    pode cair enquanto o modelo erra as bordas).
    """
    report = score(examples, {uid: resolve(s, threshold) for uid, s in predictions.items()})
    metrics = {}
    groups = {"": MODEL_LABELS, "_ids": GROUPS["IDs BR"], "_gen": GROUPS["genéricos"]}
    for name, labels in groups.items():
        counts = report.group("exact", labels)
        metrics[f"eval_f1{name}"] = counts.f1
        metrics[f"eval_recall{name}"] = counts.recall
        metrics[f"eval_precision{name}"] = counts.precision
    metrics["eval_leak"] = report.leak_rate(MODEL_LABELS)
    return metrics


def make_compute_metrics(
    examples: Sequence[Example], prompts: str, batch_size: int = 16, threshold: float = 0.5
) -> Callable[[object, object], dict[str, float]]:
    """O `compute_metrics(model, eval_dataset)` do trainer: roda inferência de verdade na
    validação e devolve `validation_metrics`. Ignora o `eval_dataset` do trainer de propósito.

    A inferência já usa o threshold da métrica (e não um piso baixo): no início do treino o modelo
    pode ficar instável e, com piso 0,1, devolver milhares de candidatos — a avaliação de 50
    textos passou de 2 s para vários minutos e encheu os 8 GB da GPU."""
    schema = entity_types(prompts)
    texts = [ex.text for ex in examples]

    def compute(model, _eval_dataset) -> dict[str, float]:
        import time

        import torch

        was_training = model.training
        model.eval()
        started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gb = torch.cuda.memory_allocated() / 1e9
            print(f"[val] {len(texts)} textos · {gb:.2f} GB alocados antes", flush=True)
        with torch.inference_mode():
            results = model.batch_extract_entities(
                texts,
                schema,
                threshold=threshold,
                include_spans=True,
                include_confidence=True,
                batch_size=batch_size,
            )
        if was_training:
            model.train()
        predictions = predictions_from_results(examples, results)
        metrics = validation_metrics(examples, predictions, threshold)
        print(
            f"[val] {time.perf_counter() - started:.1f}s · F1 {metrics['eval_f1']:.4f}", flush=True
        )
        return metrics

    return compute
