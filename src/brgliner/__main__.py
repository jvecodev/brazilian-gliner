"""Linha de comando: anonimiza um texto (argumento ou entrada padrão).

    python -m brgliner "Meu CPF é 529.982.247-25"                    # só regex
    python -m brgliner --model data/runs/v1/best "Eu, Maria Souza…"   # com o modelo
    python -m brgliner --model … --strategy fake < contrato.txt       # texto de um arquivo
    python -m brgliner --model … --json "texto"                       # spans + texto, em JSON

Depois do `pip install`, o comando `brgliner` faz o mesmo que `python -m brgliner`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence

from brgliner.anonymize import STRATEGIES, Anonymizer
from brgliner.detector import Detector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brgliner",
        description="Detecta e anonimiza dados sensíveis brasileiros (CPF, CNPJ, RG, nomes…).",
    )
    parser.add_argument(
        "text", nargs="?", help="texto a anonimizar (sem ele, lê da entrada padrão)"
    )
    parser.add_argument(
        "--model",
        help="adapter ou modelo (pasta local ou repositório do Hugging Face); sem ele, só regex",
    )
    parser.add_argument("--strategy", choices=STRATEGIES, default="tag")
    parser.add_argument("--seed", type=int, help="semente do `fake` (mesma semente, mesma saída)")
    parser.add_argument("--device", help="cpu ou cuda (padrão: GPU se houver)")
    parser.add_argument("--json", action="store_true", help="imprime spans e texto em JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    text = args.text if args.text is not None else sys.stdin.read()

    if args.model:
        detector = Detector.from_pretrained(args.model, device=args.device)
    else:
        print(
            "aviso: sem --model, só regex (nomes, endereços e datas não são detectados)",
            file=sys.stderr,
        )
        detector = Detector.regex_only()

    spans = detector.detect(text)
    anonymized = Anonymizer(args.strategy, seed=args.seed).apply(text, spans)
    if args.json:
        payload = {"text": anonymized, "spans": [dataclasses.asdict(s) for s in spans]}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(anonymized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
