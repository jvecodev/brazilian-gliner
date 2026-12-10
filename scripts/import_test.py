"""Converte o export do Label Studio (JSON) no conjunto de teste final: data/test/test.jsonl.

Uso:
    python scripts/import_test.py data/test/labelstudio/export.json

No Label Studio: Export → JSON. Só entram as tarefas revisadas e não marcadas como "descartar".
Problemas (span com espaço na ponta, fora de fronteira de palavra, sobreposto) são listados: corrija
no Label Studio, exporte de novo e rode outra vez.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from brgliner.labels import ALL_LABELS
from brgliner_data.labelstudio import from_export


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exports", type=Path, nargs="+", help="arquivo(s) JSON do Label Studio")
    parser.add_argument("--out", type=Path, default=Path("data/test/test.jsonl"))
    args = parser.parse_args()

    reviewed = [from_export(task) for path in args.exports for task in json.loads(path.read_text())]
    status = Counter(r.status for r in reviewed)
    print(f"Tarefas: {dict(status)}")

    problems = [(r.uid, p) for r in reviewed if r.status == "ok" for p in r.problems]
    for uid, problem in problems:
        print(f"  ⚠ {uid}: {problem}")

    records = [r.record for r in reviewed if r.status == "ok"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    texts: Counter[str] = Counter()
    mentions: Counter[str] = Counter()
    for record in records:
        for label, spans in record["output"]["entities"].items():
            texts[label] += bool(spans)
            mentions[label] += len(spans)
    negatives = sum(not any(r["output"]["entities"].values()) for r in records)
    print(f"\n{len(records)} exemplos em {args.out} ({negatives} sem nenhum dado pessoal)")
    print(f"{'rótulo':15s} {'textos':>6s} {'menções':>8s}")
    for label in ALL_LABELS:
        flag = "   ← menos de 10 textos: recall pouco confiável" if texts[label] < 10 else ""
        print(f"{label:15s} {texts[label]:6d} {mentions[label]:8d}{flag}")
    if problems:
        print(f"\n{len(problems)} problema(s) acima: vale corrigir antes de usar o teste.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
