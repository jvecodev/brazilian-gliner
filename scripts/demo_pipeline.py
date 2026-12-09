"""Mostra o caminho completo de UM exemplo de treino, etapa por etapa.

Uso (com o .venv ativado e o Ollama rodando):
    python scripts/demo_pipeline.py                       # qwen3:8b, gênero 0, seed 0
    python scripts/demo_pipeline.py --model gemma3:4b --genre 10 --seed 3
"""

from __future__ import annotations

import argparse
import json
import random

from brgliner_data.generators import ValueGenerator
from brgliner_data.llm import GENRES, build_prompt, fill_non_sensitive, generate
from brgliner_data.placeholders import fill
from brgliner_data.quality import template_problems
from brgliner_data.records import to_record


def title(text: str) -> None:
    print(f"\n{'=' * 100}\n{text}\n{'=' * 100}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--genre", type=int, default=0, help=f"0 a {len(GENRES) - 1}")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    genre = GENRES[args.genre]
    prompt, labels = build_prompt(genre, random.Random(args.seed))
    title(f"1. PROMPT enviado ao LLM ({genre.name}; rótulos pedidos: {', '.join(labels)})")
    print(prompt)

    output = generate(args.model, prompt, seed=args.seed)
    title(f"2. RESPOSTA do {args.model} ({output.seconds:.1f}s): texto com placeholders")
    print(output.text)

    text = fill_non_sensitive(output.text, ValueGenerator(args.seed))
    title("3. RESGATE: {DATA_1}, {VALOR_1}, {CIDADE_1}… viram texto comum")
    print(text if text != output.text else "(nada para resgatar)")

    problems = template_problems(text, ValueGenerator(args.seed))
    title("4. CONTROLE DE QUALIDADE")
    print("✅ aprovado" if not problems else "❌ reprovado: " + "; ".join(problems))
    if problems:
        return

    filled = fill(text, ValueGenerator(args.seed))
    title("5. PREENCHIMENTO: nossos geradores colocam os valores")
    print(filled.text)
    print()
    for span in filled.spans:
        flag = "  ← DV corrompido de propósito" if span in filled.corrupted else ""
        print(f"  {span.label:<15} [{span.start:>4}:{span.end:<4}] {span.text}{flag}")

    title("6. REGISTRO DE TREINO (uma linha do JSONL; só os rótulos com entidade)")
    record = to_record(filled.text, filled.spans)
    found = {k: v for k, v in record["output"]["entities"].items() if v}
    print(json.dumps({"input": record["input"], "output": {"entities": found}},
                     ensure_ascii=False, indent=2))  # fmt: skip
    empty = [k for k, v in record["output"]["entities"].items() if not v]
    print(f"\n(+ {len(empty)} rótulos vazios, que ensinam ao modelo o que NÃO está no texto)")


if __name__ == "__main__":
    main()
