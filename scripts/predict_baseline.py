"""Fase 4: roda um baseline zero-shot no teste congelado e grava as previsões.

Uso (com o .venv do projeto ativado):
    python scripts/predict_baseline.py regex
    python scripts/predict_baseline.py fastino --prompts rotulo
    python scripts/predict_baseline.py fastino --prompts descricao
    python scripts/predict_baseline.py gliner25 --prompts descricao

O `urchade` usa a biblioteca `gliner` (v1), que rebaixaria o `transformers` do projeto, então roda
num venv só dele (ver README, "Avaliação"):
    ~/.venvs/gliner-v1/bin/python scripts/predict_baseline.py urchade --prompts descricao

Fase 5, o modelo treinado (adapter LoRA; o prompt é lido do resumo.json do treino):
    python scripts/predict_baseline.py lora --adapter data/runs/v1/best

Fase 7, na validação em vez do teste (é onde se compara e se ajusta):
    python scripts/predict_baseline.py lora --adapter data/runs/v1/best \
        --gold data/synthetic/val.jsonl --out-dir data/eval/val-v1/preds

Grava data/eval/preds/<baseline>-<prompts>.jsonl com threshold baixo (0,1); o threshold de
verdade é aplicado no `report_baselines.py`. Nada aqui ajusta nada: o teste só é lido.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from brgliner.labels import ALL_LABELS, DESCRIPTIONS, MODEL_LABELS
from brgliner.spans import Span
from brgliner_data.evaluation import Example, load_gold, write_predictions

MODELS = {
    "fastino": "fastino/gliner2-privacy-filter-PII-multi",
    "gliner25": "fastino/gliner2.5-multi-v1",
    "urchade": "urchade/gliner_multi_pii-v1",
}
FLOOR = 0.1  # threshold do passe: baixo, para o relatório poder testar vários depois


def prompt_names(prompts: str) -> dict[str, str]:
    """Nome que o modelo vê → nosso rótulo. `rotulo`: "titulo_eleitor"; `descricao`: inglês."""
    if prompts == "rotulo":
        return {label: label for label in ALL_LABELS}
    return {DESCRIPTIONS[label]: label for label in ALL_LABELS}


def run_regex(examples: list[Example]) -> dict[str, list[Span]]:
    from brgliner.regex_only import detect

    return {ex.uid: detect(ex.text) for ex in examples}


def run_gliner2(
    examples: list[Example],
    model_name: str,
    prompts: str,
    batch_size: int,
    labels: tuple[str, ...] = ALL_LABELS,
):
    import torch
    from gliner2 import AutoExtractor

    from brgliner_data.finetune import entity_types as schema

    model = AutoExtractor.from_pretrained(model_name)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    # gliner2 aceita {rótulo: descrição}: o nome continua o nosso e a descrição dá o contexto.
    entity_types = schema(prompts, labels)
    with torch.inference_mode():
        results = model.batch_extract_entities(
            [ex.text for ex in examples],
            entity_types,
            threshold=FLOOR,
            include_spans=True,
            include_confidence=True,
            batch_size=batch_size,
        )
    predictions = {}
    for ex, result in zip(examples, results, strict=True):
        predictions[ex.uid] = [
            Span(e["start"], e["end"], label, e["text"], e["confidence"])
            for label, entities in result["entities"].items()
            for e in entities
        ]
    return predictions


def run_gliner_v1(examples: list[Example], model_name: str, prompts: str):
    """GLiNER v1 só aceita o nome do rótulo; no modo `descricao`, a descrição vira o nome."""
    import torch
    from gliner import GLiNER

    names = prompt_names(prompts)
    model = GLiNER.from_pretrained(model_name)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    predictions = {}
    with torch.inference_mode():
        for ex in examples:
            found = model.predict_entities(
                ex.text, list(names), threshold=FLOOR, flat_ner=False, multi_label=True
            )
            predictions[ex.uid] = [
                Span(e["start"], e["end"], names[e["label"]], e["text"], e["score"]) for e in found
            ]
    return predictions


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", choices=["regex", *MODELS, "lora"])
    parser.add_argument("--adapter", type=Path, help="pasta do adapter (só para `lora`)")
    parser.add_argument("--prompts", choices=["rotulo", "descricao"], default="descricao")
    parser.add_argument(
        "--gold",
        "--test",
        dest="gold",
        type=Path,
        default=Path("data/test/test.jsonl"),
        help="gabarito (o teste, ou a validação: data/synthetic/val.jsonl)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval/preds"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    examples = load_gold(args.gold)
    started = time.perf_counter()
    if args.baseline == "regex":
        name, predictions = "regex", run_regex(examples)
    elif args.baseline == "lora":
        if args.adapter is None:
            parser.error("lora precisa de --adapter data/runs/<nome>/best")
        # O prompt tem de ser o mesmo do treino: vem do resumo da rodada, não da linha de comando.
        summary = json.loads((args.adapter.parent / "resumo.json").read_text())
        args.prompts = summary["prompts"]
        name = f"lora-{args.adapter.parent.name}"
        MODELS["lora"] = str(args.adapter)
        predictions = run_gliner2(
            examples, str(args.adapter), args.prompts, args.batch_size, MODEL_LABELS
        )
    elif args.baseline == "urchade":
        name = f"urchade-{args.prompts}"
        predictions = run_gliner_v1(examples, MODELS["urchade"], args.prompts)
    else:
        name = f"{args.baseline}-{args.prompts}"
        predictions = run_gliner2(examples, MODELS[args.baseline], args.prompts, args.batch_size)
    seconds = time.perf_counter() - started

    out = args.out_dir / f"{name}.jsonl"
    write_predictions(
        out,
        predictions,
        baseline=name,
        model=MODELS.get(args.baseline, "regex + DV"),
        prompts=None if args.baseline == "regex" else args.prompts,
        floor=FLOOR,
        seconds=round(seconds, 1),
        texts=len(examples),
    )
    found = sum(len(spans) for spans in predictions.values())
    print(f"{name}: {len(examples)} textos em {seconds:.1f}s, {found} candidatos → {out}")


if __name__ == "__main__":
    main()
