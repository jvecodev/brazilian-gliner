"""Fase 8: mescla o adapter LoRA no modelo base e confere que nada mudou.

Uso (com o .venv do projeto ativado):
    python scripts/merge_lora.py data/runs/brgliner-lora-v1/best
    python scripts/merge_lora.py data/runs/brgliner-lora-v1/best --out data/runs/v1-merged

O adapter guarda só a "correção" (13 MB) e precisa do modelo base (1,2 GB) para funcionar. Mesclar
soma a correção aos pesos do base e grava um modelo único, que carrega sem o `peft` e sem baixar
o base. Depois de gravar, o script carrega os dois de novo e compara as previsões nos textos da
validação: os spans têm de ser os mesmos e as confianças, quase iguais (a soma muda a ordem das
contas de ponto flutuante, então diferenças na 4.ª casa são esperadas).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from brgliner.model import Model
from brgliner_data.evaluation import load_gold

SCORE_TOLERANCE = 0.01


def merge(adapter: Path, out: Path) -> None:
    from gliner2 import AutoExtractor

    peft_model = AutoExtractor.from_pretrained(str(adapter))
    merged = peft_model.merge_and_unload()
    if out.exists():
        shutil.rmtree(out)
    merged.save_pretrained(str(out), merge_lora=False)


def compare(adapter: Path, merged: Path, texts: list[str], device: str | None) -> dict:
    results = {}
    for name, path in (("adapter", adapter), ("mesclado", merged)):
        model = Model.from_pretrained(path, device=device, threshold=0.3)
        model.predict_batch(texts[:8])  # aquecimento: o primeiro lote paga a compilação
        start = time.perf_counter()
        results[name] = model.predict_batch(texts)
        results[f"{name}_s"] = time.perf_counter() - start
        del model
    same_spans = differing = 0
    max_delta = 0.0
    for a, m in zip(results["adapter"], results["mesclado"], strict=True):
        key_a = [(s.start, s.end, s.label) for s in a]
        key_m = [(s.start, s.end, s.label) for s in m]
        if key_a == key_m:
            same_spans += 1
            deltas = (abs(x.score - y.score) for x, y in zip(a, m, strict=True))
            max_delta = max(max_delta, *deltas, 0.0)
        else:
            differing += 1
    return {
        "textos": len(texts),
        "textos_iguais": same_spans,
        "textos_diferentes": differing,
        "maior_diferenca_de_confianca": round(max_delta, 5),
        "segundos_adapter": round(results["adapter_s"], 1),
        "segundos_mesclado": round(results["mesclado_s"], 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("adapter", type=Path, help="pasta do adapter (com adapter_config.json)")
    parser.add_argument("--out", type=Path, help="pasta de saída (padrão: <adapter>/../merged)")
    parser.add_argument("--val", type=Path, default=Path("data/synthetic/val.jsonl"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    out = args.out or args.adapter.parent / "merged"

    merge(args.adapter, out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    print(f"modelo mesclado em {out} ({size:.2f} GB)")

    texts = [example.text for example in load_gold(args.val)]
    report = compare(args.adapter, out, texts, args.device)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    ok = (
        report["textos_diferentes"] == 0
        and report["maior_diferenca_de_confianca"] <= SCORE_TOLERANCE
    )
    print("OK: o mesclado prevê o mesmo que o adapter" if ok else "ATENÇÃO: previsões mudaram")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
