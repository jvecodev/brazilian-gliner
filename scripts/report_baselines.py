"""Fases 4, 5 e 7: compara baselines, modelo treinado e pipeline completo (`predict_baseline.py`).

Uso:
    python scripts/report_baselines.py                 # teste congelado, threshold 0,5
    python scripts/report_baselines.py --threshold 0.3
    python scripts/report_baselines.py --gold data/synthetic/val.jsonl \\
        --preds data/eval/val-v1/preds --out data/eval/val-v1.md      # na validação

Gera um markdown (por padrão data/eval/baselines.md, e imprime no terminal):
1. resumo por sistema: P/R/F1 exatos por grupo de rótulos + taxa de vazamento. Além dos
   arquivos gravados, entra o híbrido zero-shot "regex+fastino-*" (regex nos IDs brasileiros,
   checkpoint base nos genéricos): é a arquitetura final sem treino, a régua do fine-tuning.
   Para cada `lora-*` entram quatro sistemas:
   - `lora-* + cnj`: LoRA em tudo, regex só no processo_cnj (o oficial da v1);
   - `fusão lora-*`: o pipeline completo, o mesmo que `brgliner.Detector` (fase 7);
   - `regex+lora-*` (regex nos IDs, LoRA nos genéricos) e `regex∪lora-*` (união).
   O ★ marca o sistema oficial (`--official`), escolhido ANTES de olhar o gabarito;
2. recall exato por rótulo, lado a lado;
3. sensibilidade ao threshold (0,3 / 0,5 / 0,7), só para ver a tendência: o teste NÃO escolhe
   threshold — a calibração é feita na validação.

Só contam os rótulos que o gabarito anota: a validação sintética não anota `processo_cnj`, então
o que a regex acha dele lá não vira falso positivo.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from brgliner.detector import combine
from brgliner.spans import Span
from brgliner_data.evaluation import (
    GROUPS,
    annotated_labels,
    hybrid,
    load_gold,
    read_predictions,
    resolve,
    score,
    union,
    with_regex_only,
)

SWEEP = (0.3, 0.5, 0.7)
OFFICIAL = "★ "
OFFICIAL_SYSTEMS = {
    "lora+cnj": "LoRA em tudo, regex só no `processo_cnj` (o oficial da v1, decisão 47)",
    "fusao": "o pipeline completo: LoRA + regex + fusão, como no `brgliner.Detector` (decisão 50)",
}

Raw = dict[str, list[Span]]
# Um sistema é uma função threshold → previsões já sem sobreposição. A fusão precisa disso:
# o threshold filtra o modelo ANTES de fundir, não depois.
Predict = Callable[[float], dict[str, Sequence[Span]]]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def plain(raw: Raw) -> Predict:
    return lambda t: {uid: resolve(spans, t) for uid, spans in raw.items()}


def fused(model: Raw, texts: dict[str, str]) -> Predict:
    return lambda t: {
        uid: combine(text, [s for s in model.get(uid, ()) if s.score >= t])
        for uid, text in texts.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gold", "--test", dest="gold", type=Path, default=Path("data/test/test.jsonl")
    )
    parser.add_argument("--preds", type=Path, default=Path("data/eval/preds"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--official", choices=list(OFFICIAL_SYSTEMS), default="lora+cnj")
    parser.add_argument("--out", type=Path, default=Path("data/eval/baselines.md"))
    args = parser.parse_args()

    gold = load_gold(args.gold)
    labels = annotated_labels(args.gold)
    groups = {name: [lab for lab in group if lab in labels] for name, group in GROUPS.items()}
    texts = {e.uid: e.text for e in gold}

    loaded = [read_predictions(path) for path in sorted(args.preds.glob("*.jsonl"))]
    by_name = {meta["baseline"]: (meta, raw) for meta, raw in loaded}
    systems: list[tuple[dict, Predict]] = [
        (meta, plain(raw)) for meta, raw in loaded if not meta["baseline"].startswith("lora-")
    ]
    if "regex" in by_name:
        regex_meta, regex_raw = by_name["regex"]

        def renamed(name: str, new_name: str) -> dict:
            meta = by_name[name][0]
            return {**meta, "baseline": new_name,
                    "seconds": meta["seconds"] + regex_meta["seconds"]}  # fmt: skip

        # Só o checkpoint base e os modelos treinados a partir dele (escolha feita antes de olhar).
        for name in [n for n in by_name if n.startswith("fastino-")]:
            systems.append(
                (renamed(name, f"regex+{name}"), plain(hybrid(regex_raw, by_name[name][1])))
            )
        # O LoRA sozinho sai: sem a regex do processo_cnj ele perderia um rótulo que nunca aprendeu.
        for name in [n for n in by_name if n.startswith("lora-")]:
            raw = by_name[name][1]
            star = {key: OFFICIAL if key == args.official else "" for key in OFFICIAL_SYSTEMS}
            systems += [
                (renamed(name, f"{star['lora+cnj']}{name} + cnj"),
                 plain(with_regex_only(regex_raw, raw))),
                (renamed(name, f"{star['fusao']}fusão {name}"), fused(raw, texts)),
                (renamed(name, f"regex+{name}"), plain(hybrid(regex_raw, raw))),
                (renamed(name, f"regex∪{name}"), plain(union(regex_raw, raw))),
            ]  # fmt: skip

    runs = []
    for meta, predict in systems:
        reports = {}
        for t in {*SWEEP, args.threshold}:
            predictions = {
                uid: [s for s in spans if s.label in labels] for uid, spans in predict(t).items()
            }
            reports[t] = score(gold, predictions)
        runs.append((meta, reports))
    if not runs:
        raise SystemExit(f"nenhuma previsão em {args.preds}: rode scripts/predict_baseline.py")

    t = args.threshold
    n_entities = sum(len(e.spans) for e in gold)
    lines = [
        "# Avaliação: baselines zero-shot, modelo treinado e pipeline completo\n",
        f"Gabarito `{args.gold}`: {len(gold)} textos, {n_entities} entidades, {len(labels)} "
        f"rótulos anotados. Threshold {t:g}. Valores em %. Exato = mesmo rótulo e mesmas bordas. "
        "Vazamento = entidade sem nenhuma previsão em cima (de qualquer rótulo).\n",
        f"Sistema oficial ({OFFICIAL.strip()}): {OFFICIAL_SYSTEMS[args.official]}, escolhido "
        "antes de olhar este gabarito. Os outros sistemas do modelo treinado são comparações.\n",
        "## Resumo\n",
        "| Sistema | Prompts | " + " | ".join(f"{g} P | {g} R | {g} F1" for g in groups)
        + " | Vazamento | s/texto |",
        "|---|---|" + "---|" * (3 * len(groups) + 2),
    ]  # fmt: skip
    for meta, reports in runs:
        r = reports[t]
        cells = []
        for group in groups.values():
            c = r.group("exact", group)
            cells += [pct(c.precision), pct(c.recall), pct(c.f1)]
        speed = meta["seconds"] / meta["texts"]
        lines.append(f"| {meta['baseline']} | {meta['prompts'] or '—'} | " + " | ".join(cells)
                     + f" | {pct(r.leak_rate(labels))} | {speed:.3f} |")  # fmt: skip

    lines += [
        "\n## Recall exato por rótulo\n",
        "| Rótulo | n | " + " | ".join(m["baseline"] for m, _ in runs) + " |",
        "|---|---|" + "---|" * len(runs),
    ]
    for label in labels:
        n = runs[0][1][t].gold[label]
        cells = [pct(reports[t].exact[label].recall) for _, reports in runs]
        lines.append(f"| {label} | {n} | " + " | ".join(cells) + " |")

    lines += [
        "\n## Exato × parcial × vazamento (todos os rótulos)\n",
        "Parcial = mesmo rótulo e pelo menos um caractere em comum (borda errada conta).\n",
        "| Sistema | F1 exato | F1 parcial | Recall parcial | Vazamento |",
        "|---|---|---|---|---|",
    ]
    for meta, reports in runs:
        r = reports[t]
        ex, pa = r.group("exact", labels), r.group("partial", labels)
        lines.append(f"| {meta['baseline']} | {pct(ex.f1)} | {pct(pa.f1)} | {pct(pa.recall)} "
                     f"| {pct(r.leak_rate(labels))} |")  # fmt: skip

    lines += [
        "\n## Sensibilidade ao threshold (F1 / recall exatos, todos os rótulos)\n",
        "Só tendência: o threshold é calibrado na validação, nunca no teste.\n",
        "| Sistema | " + " | ".join(f"{s:g}" for s in SWEEP) + " |",
        "|---|" + "---|" * len(SWEEP),
    ]
    for meta, reports in runs:
        cells = []
        for s in SWEEP:
            c = reports[s].group("exact", labels)
            cells.append(f"{pct(c.f1)} / {pct(c.recall)}")
        lines.append(f"| {meta['baseline']} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
