"""Gera o dataset sintético de treino (fase 2). Demora horas: o LLM escreve ~3 mil textos.

Uso (com o .venv ativado e o Ollama rodando):
    python scripts/build_dataset.py                          # completo: 6000 treino + 600 validação
    python scripts/build_dataset.py --train 40 --val 10 --out data/synthetic-teste   # ensaio rápido

v2 (sem rodar o LLM de novo): copie o cache do gemma e do LeNER para a pasta nova; os templates são
refeitos em segundos e as datas ganham anos espalhados na montagem.
    mkdir -p data/synthetic-v2/cache
    cp data/synthetic/cache/{llm,llm_negativo,lener}.jsonl data/synthetic-v2/cache/
    python scripts/build_dataset.py --out data/synthetic-v2

Pode interromper (Ctrl+C) e rodar de novo: continua de onde parou, sem mudar o que já foi feito.

Saída em data/synthetic/:
    train.jsonl, val.jsonl   o dataset, no formato da gliner2
    stats.json               rótulos, fontes, negativos, IDs corrompidos e motivos de descarte
    cache/                   cada tentativa de cada fonte (é o que permite retomar)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from brgliner_data.dataset import LLM_SOURCES, SHARES, Builder, Config


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--val", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="gemma3:4b", help="LLM do Ollama (decisão 29)")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--sources", nargs="+", choices=list(SHARES), default=list(SHARES))
    args = parser.parse_args()

    config = Config(args.out, args.train, args.val, args.seed, args.model,
                    sources=tuple(args.sources))  # fmt: skip
    print(f"Metas por fonte: {config.targets}")

    builder = Builder(config)
    # Com o cache do LLM completo (ex.: a v2, que reaproveita os textos do gemma), não precisa
    # do Ollama.
    if any(s in LLM_SOURCES and not builder.cached(s) for s in config.sources):
        import ollama

        try:
            ollama.show(args.model)
        except Exception as error:  # Ollama parado ou modelo não baixado
            print(f"Ollama indisponível ou sem o modelo {args.model}: {error}")
            return 1

    start = time.perf_counter()
    stats = builder.run()
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    from gliner2.training.data import TrainingDataset

    for split in ("train", "val"):
        report = TrainingDataset.load(str(args.out / f"{split}.jsonl")).validate(
            raise_on_error=False
        )
        print(f"validação da gliner2 ({split}): {report['valid']}/{report['total']} válidos")
    print(f"\nPronto em {(time.perf_counter() - start) / 60:.0f} min. Arquivos em {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
