"""Bake-off do LLM gerador: os mesmos prompts para cada modelo, lado a lado.

Uso (com o .venv ativado e o Ollama rodando):
    python scripts/bakeoff.py                                   # qwen3:8b × gemma3:4b, 20 prompts
    python scripts/bakeoff.py --models qwen3:8b gemma3:4b --n 20 --seed 0

Gera data/bakeoff/relatorio.md: um resumo automático (taxa de aprovação, velocidade) e, para cada
prompt, o texto de cada modelo já preenchido, com as entidades em **negrito**. As checagens
automáticas pegam erros de formato; a naturalidade do português é você quem julga, lendo.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from brgliner_data.generators import ValueGenerator
from brgliner_data.llm import GENRES, build_prompt, fill_non_sensitive, generate
from brgliner_data.placeholders import TemplateError, fill
from brgliner_data.quality import missing_labels, template_problems

OUT_DIR = Path("data/bakeoff")


def highlight(template: str, generator: ValueGenerator) -> str:
    """Texto preenchido com cada entidade em **negrito** (rótulo em sobrescrito)."""
    try:
        filled = fill(template, generator)
    except TemplateError:
        return template
    out, cursor = [], 0
    for span in filled.spans:
        out.append(filled.text[cursor : span.start])
        out.append(f"**{span.text}**<sup>{span.label}</sup>")
        cursor = span.end
    out.append(filled.text[cursor:])
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=["qwen3:8b", "gemma3:4b"])
    parser.add_argument("--n", type=int, default=20, help="quantos prompts")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    prompts = [build_prompt(GENRES[i % len(GENRES)], rng) + (GENRES[i % len(GENRES)],)
               for i in range(args.n)]  # fmt: skip

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for model in args.models:
        for i, (prompt, required, genre) in enumerate(prompts):
            output = generate(model, prompt, seed=args.seed + i)
            text = fill_non_sensitive(output.text, ValueGenerator(seed=i))
            problems = template_problems(text, ValueGenerator(seed=i))
            missing = missing_labels(text, required)
            results.append({"model": model, "i": i, "genre": genre.name, "required": required,
                            "raw": output.text, "text": text, "problems": problems,
                            "missing": missing, "seconds": output.seconds,
                            "tokens_per_second": output.tokens_per_second})  # fmt: skip
            status = "ok" if not problems else "; ".join(problems)
            status += f" (faltou: {', '.join(missing)})" if missing else ""
            print(f"[{model}] {i + 1:>2}/{args.n} {output.seconds:5.1f}s  {status}")

    with (OUT_DIR / "resultados.jsonl").open("w") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lines = ["# Bake-off do LLM gerador\n",
             "| Modelo | Aprovados | Usou todos os rótulos pedidos | s/texto | tokens/s |",
             "|---|---|---|---|---|"]  # fmt: skip
    for model in args.models:
        rows = [r for r in results if r["model"] == model]
        ok = sum(not r["problems"] for r in rows)
        secs = sum(r["seconds"] for r in rows) / len(rows)
        tps = sum(r["tokens_per_second"] for r in rows) / len(rows)
        complete = sum(not r["missing"] for r in rows)
        lines.append(
            f"| `{model}` | {ok}/{len(rows)} | {complete}/{len(rows)} | {secs:.1f} | {tps:.0f} |"
        )
    for i, (_, required, genre) in enumerate(prompts):
        lines.append(f"\n---\n\n## {i + 1}. {genre.name} — pede: {', '.join(required)}\n")
        for r in (r for r in results if r["i"] == i):
            verdict = "✅" if not r["problems"] else "❌ " + "; ".join(r["problems"])
            verdict += f" (faltou: {', '.join(r['missing'])})" if r["missing"] else ""
            lines.append(f"### `{r['model']}` {verdict}\n")
            lines.append(highlight(r["text"], ValueGenerator(seed=i)) + "\n")
    report = OUT_DIR / "relatorio.md"
    report.write_text("\n".join(lines))
    print(f"\nRelatório: {report}")


if __name__ == "__main__":
    main()
