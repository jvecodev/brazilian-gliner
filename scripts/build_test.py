"""Prepara o conjunto de teste (fase 3) para a revisão no Label Studio.

Uso (com o .venv ativado e o Ollama rodando):
    python scripts/build_test.py                 # ~270 textos do qwen3:8b, ~30 min
    python scripts/build_test.py --positives 5 --negatives 2 --out data/test-ensaio   # ensaio

1. o qwen3:8b escreve os textos (pode interromper e rodar de novo: continua do cache);
2. junta os textos escritos à mão de data/test/manual.txt (criado vazio, com instruções, na
   primeira vez);
3. descarta textos parecidos demais com o treino (sequências de 8 palavras em comum);
4. pré-anota: spans dos placeholders (exatos) + regex + modelo base da Fastino (zero-shot);
5. grava em data/test/labelstudio/ a configuração do projeto e as tarefas para importar.

Rodar de novo depois de escrever mais textos à mão é rápido: o qwen vem todo do cache.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections import Counter
from pathlib import Path

from brgliner.labels import GENERIC
from brgliner_data.labelstudio import config_xml, to_task
from brgliner_data.testset import (
    MANUAL_HEADER,
    TestBuilder,
    manual_items,
    overlap,
    suggestions,
    train_shingles,
)


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="qwen3:8b", help="LLM do teste (decisão 29)")
    parser.add_argument("--positives", type=int, default=230, help="textos com dados pessoais")
    parser.add_argument("--negatives", type=int, default=40, help="textos sem dado pessoal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/test"))
    parser.add_argument("--manual", type=Path, default=None, help="padrão: <out>/manual.txt")
    parser.add_argument("--train", type=Path, default=Path("data/synthetic/train.jsonl"))
    parser.add_argument("--max-overlap", type=float, default=0.3)
    parser.add_argument("--threshold", type=float, default=0.4, help="sugestões do modelo base")
    args = parser.parse_args()
    manual = args.manual or args.out / "manual.txt"

    builder = TestBuilder(args.out, args.model, args.seed)
    targets = {"qwen": args.positives, "qwen_negativo": args.negatives}
    needs_llm = any(builder.accepted(kind) < target for kind, target in targets.items())
    if needs_llm:  # com o cache completo (ex.: só mudou o manual.txt), o Ollama nem é chamado
        import ollama

        try:
            ollama.show(args.model)
        except Exception as error:
            print(f"Ollama indisponível ou sem o modelo {args.model}: {error}")
            return 1
    items = [item for kind, target in targets.items() for item in builder.generate(kind, target)]
    if needs_llm:
        with contextlib.suppress(Exception):  # tira o qwen da GPU para caber o modelo das sugestões
            ollama.generate(model=args.model, prompt="", keep_alive=0)

    if not manual.exists():
        manual.parent.mkdir(parents=True, exist_ok=True)
        manual.write_text(MANUAL_HEADER, encoding="utf-8")
        print(f"Criei {manual} com instruções: escreva seus textos e rode de novo.")
    manual_all = manual_items(manual, args.seed)
    for item in manual_all:
        if not item.ok:
            print(f"  texto manual {item.uid} ignorado: {item.reason}")
    items += [item for item in manual_all if item.ok]

    if args.train.exists():
        train = train_shingles(args.train)
        kept = []
        for item in items:
            if (share := overlap(item.text, train)) > args.max_overlap:
                print(f"  {item.uid} descartado: {share:.0%} parecido com o treino")
            else:
                kept.append(item)
        items = kept
    else:
        print(f"Aviso: {args.train} não existe; pulei a checagem de contaminação.")

    from brgliner_data.name_filter import NameLeakFilter

    print("Pré-anotando com o modelo base…")
    model = NameLeakFilter(threshold=args.threshold)
    zero_shot = model.extract([item.text for item in items], GENERIC)

    out = args.out / "labelstudio"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.xml").write_text(config_xml(), encoding="utf-8")
    tasks: dict[str, list[dict]] = {"qwen": [], "manual": []}
    origins: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    for item, found in zip(items, zero_shot, strict=True):
        pre = suggestions(item, found)
        origins.update(s.origin for s in pre)
        labels.update({s.span.label for s in pre})
        group = "manual" if item.source == "manual" else "qwen"
        meta = {"fonte": item.source, "genero": item.genre}
        tasks[group].append(to_task(item.uid, item.text, pre, **meta))
    for group, rows in tasks.items():
        path = out / f"tarefas_{group}.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(rows):4d} tarefas em {path}")

    print(f"\nSugestões por origem: {dict(origins)}")
    print("Textos com sugestão de cada rótulo (antes da revisão):")
    for label, n in labels.most_common():
        print(f"  {label:15s} {n:4d}{'   ← pouco' if n < 12 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
