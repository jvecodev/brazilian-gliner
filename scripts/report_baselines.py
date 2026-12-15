"""Fases 4 e 5: compara baselines e modelo treinado a partir das previsões de `predict_baseline.py`.

Uso:
    python scripts/report_baselines.py                 # threshold principal 0,5
    python scripts/report_baselines.py --threshold 0.3

Gera data/eval/baselines.md (e imprime no terminal):
1. resumo por baseline: P/R/F1 exatos por grupo de rótulos + taxa de vazamento. Além dos
   arquivos gravados, entra o híbrido zero-shot "regex+fastino-*" (regex nos IDs brasileiros,
   checkpoint base nos genéricos): é a arquitetura final sem treino, a régua do fine-tuning.
   Para cada `lora-*` entram três sistemas: o oficial (★, LoRA + regex só no processo_cnj),
   o híbrido `regex+lora-*` e a união `regex∪lora-*`;
2. recall exato por rótulo, lado a lado;
3. sensibilidade ao threshold (0,3 / 0,5 / 0,7), só para ver a tendência: o teste NÃO escolhe
   threshold — a calibração é feita na validação, na fase 6.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from brgliner.labels import ALL_LABELS
from brgliner_data.evaluation import (
    GROUPS,
    hybrid,
    load_gold,
    read_predictions,
    resolve,
    score,
    union,
    with_regex_only,
)

SWEEP = (0.3, 0.5, 0.7)
OFFICIAL = "★ "  # marca o sistema oficial: LoRA + regex só no processo_cnj


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", type=Path, default=Path("data/test/test.jsonl"))
    parser.add_argument("--preds", type=Path, default=Path("data/eval/preds"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=Path("data/eval/baselines.md"))
    args = parser.parse_args()

    gold = load_gold(args.test)
    loaded = [read_predictions(path) for path in sorted(args.preds.glob("*.jsonl"))]
    by_name = {meta["baseline"]: (meta, raw) for meta, raw in loaded}
    if "regex" in by_name:
        regex_meta, regex_raw = by_name["regex"]

        def combined(name: str, prefix: str, combine) -> tuple[dict, dict]:
            meta, raw = by_name[name]
            meta = {**meta, "baseline": f"{prefix}{name}",
                    "seconds": meta["seconds"] + regex_meta["seconds"]}  # fmt: skip
            return meta, combine(regex_raw, raw)

        # Só o checkpoint base e os modelos treinados a partir dele (escolha feita antes de olhar).
        for name in [n for n in by_name if n.startswith("fastino-")]:
            loaded.append(combined(name, "regex+", hybrid))
        # Sistemas do modelo treinado, fixados na validação ANTES de rodar o teste. O LoRA
        # sozinho sai: sem a regex do processo_cnj ele perderia um rótulo que nunca aprendeu.
        loras = [n for n in by_name if n.startswith("lora-")]
        loaded = [(meta, raw) for meta, raw in loaded if meta["baseline"] not in loras]
        for name in loras:
            loaded += [
                combined(name, OFFICIAL, with_regex_only),
                combined(name, "regex+", hybrid),
                combined(name, "regex∪", union),
            ]

    runs = []
    for meta, raw in loaded:
        reports = {}
        for t in {*SWEEP, args.threshold}:
            reports[t] = score(gold, {uid: resolve(spans, t) for uid, spans in raw.items()})
        runs.append((meta, reports))
    if not runs:
        raise SystemExit(f"nenhuma previsão em {args.preds}: rode scripts/predict_baseline.py")

    t = args.threshold
    lines = [
        "# Avaliação no teste: baselines zero-shot e modelo treinado\n",
        f"Teste congelado: {len(gold)} textos, {sum(len(e.spans) for e in gold)} entidades. "
        f"Threshold {t:g}. Valores em %. Exato = mesmo rótulo e mesmas bordas. "
        "Vazamento = entidade sem nenhuma previsão em cima (de qualquer rótulo).\n",
        f"Modelo treinado: `{OFFICIAL}lora-*` é o sistema oficial (LoRA em tudo, regex só no "
        "`processo_cnj`), escolhido na validação antes de rodar o teste. `regex+lora-*` "
        "(regex nos IDs, LoRA nos genéricos) e `regex∪lora-*` (união) são só comparações.\n",
        "## Resumo\n",
        "| Baseline | Prompts | " + " | ".join(f"{g} P | {g} R | {g} F1" for g in GROUPS)
        + " | Vazamento | s/texto |",
        "|---|---|" + "---|" * (3 * len(GROUPS) + 2),
    ]  # fmt: skip
    for meta, reports in runs:
        r = reports[t]
        cells = []
        for labels in GROUPS.values():
            c = r.group("exact", labels)
            cells += [pct(c.precision), pct(c.recall), pct(c.f1)]
        speed = meta["seconds"] / meta["texts"]
        lines.append(f"| {meta['baseline']} | {meta['prompts'] or '—'} | " + " | ".join(cells)
                     + f" | {pct(r.leak_rate(ALL_LABELS))} | {speed:.3f} |")  # fmt: skip

    lines += [
        "\n## Recall exato por rótulo\n",
        "| Rótulo | n | " + " | ".join(m["baseline"] for m, _ in runs) + " |",
        "|---|---|" + "---|" * len(runs),
    ]
    for label in ALL_LABELS:
        n = runs[0][1][t].gold[label]
        cells = [pct(reports[t].exact[label].recall) for _, reports in runs]
        lines.append(f"| {label} | {n} | " + " | ".join(cells) + " |")

    lines += [
        "\n## Exato × parcial × vazamento (todos os rótulos)\n",
        "Parcial = mesmo rótulo e pelo menos um caractere em comum (borda errada conta).\n",
        "| Baseline | F1 exato | F1 parcial | Recall parcial | Vazamento |",
        "|---|---|---|---|---|",
    ]
    for meta, reports in runs:
        r = reports[t]
        ex, pa = r.group("exact", ALL_LABELS), r.group("partial", ALL_LABELS)
        lines.append(f"| {meta['baseline']} | {pct(ex.f1)} | {pct(pa.f1)} | {pct(pa.recall)} "
                     f"| {pct(r.leak_rate(ALL_LABELS))} |")  # fmt: skip

    lines += [
        "\n## Sensibilidade ao threshold (F1 / recall exatos, todos os rótulos)\n",
        "Só tendência: o threshold é calibrado na validação (fase 6), nunca no teste.\n",
        "| Baseline | " + " | ".join(f"{s:g}" for s in SWEEP) + " |",
        "|---|" + "---|" * len(SWEEP),
    ]
    for meta, reports in runs:
        cells = []
        for s in SWEEP:
            c = reports[s].group("exact", ALL_LABELS)
            cells.append(f"{pct(c.f1)} / {pct(c.recall)}")
        lines.append(f"| {meta['baseline']} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
