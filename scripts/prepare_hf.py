"""Fase 8: monta, em data/release/, as pastas que vão para o Hugging Face. Não publica nada.

Uso (com o .venv do projeto ativado, depois do `merge_lora.py`):
    python scripts/prepare_hf.py --hf-user SEU_USUARIO
    python scripts/prepare_hf.py --hf-user SEU_USUARIO --with-test   # publica o teste também

Resultado:
    data/release/model/     modelo mesclado + adapter/ + README.md (model card) + NOTICE
    data/release/dataset/   train.jsonl + validation.jsonl (+ test.jsonl) + README.md + NOTICE
    data/release/space/     a demo Gradio (app.py + requirements.txt + README.md do Space)

Os cards ficam em docs/hf/ (versionados no git); aqui só se trocam os marcadores {HF_USER},
{SPLITS_TABLE} etc. pelos valores desta rodada. A publicação é um passo à parte, à mão:
    hf upload SEU_USUARIO/brgliner-pii-v1 data/release/model
    hf upload SEU_USUARIO/brgliner-pii-synthetic data/release/dataset --repo-type dataset
    hf upload SEU_USUARIO/brgliner-demo data/release/space --repo-type space
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

DOCS = Path("docs/hf")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "config.json")

GEMMA_NOTICE = (
    "Gemma is provided under and subject to the Gemma Terms of Use found at "
    "gemma.ai/resources/terms"
)

MIT_TEXT = """\
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

MODEL_NOTICE = f"""\
brgliner-pii-v1

Este modelo é o fastino/gliner2-privacy-filter-PII-multi (Apache License 2.0) ajustado com LoRA
pelo projeto brazilian-gliner (https://github.com/jvecodev/brazilian-gliner); os pesos foram
modificados.

Parte dos textos de treino foi gerada com o Gemma 3 (gemma3:4b).
{GEMMA_NOTICE}
"""

DATASET_NOTICE = f"""\
brgliner-pii-synthetic

Parte dos textos foi gerada com o Gemma 3 (gemma3:4b).
{GEMMA_NOTICE}

Os textos do teste foram gerados com o Qwen3 (qwen3:8b, Apache License 2.0).

Parte dos textos vem do LeNER-Br (https://github.com/peluz/lener-br), com os nomes trocados:

MIT License

Copyright (c) 2022 Pedro Henrique Luz de Araujo

{MIT_TEXT}"""

TEST_SECTION = """\
## Teste

`test.jsonl` tem 300 textos e 1.187 entidades, feitos para serem o mais diferentes possível do
treino: outro LLM (`qwen3:8b`), outros gêneros de texto, outros valores e 46 textos escritos à
mão. Todos foram revisados por uma pessoa no Label Studio. Tem um rótulo a mais, `processo_cnj`
(número de processo), que não está no treino porque no projeto esse rótulo é só da regex; por
isso fica numa configuração separada:

```python
from datasets import load_dataset

treino = load_dataset("{HF_USER}/brgliner-pii-synthetic")          # train + validation
teste = load_dataset("{HF_USER}/brgliner-pii-synthetic", "test")   # test
```

**Não use o teste para treinar nem para ajustar nada** (threshold, escolha de checkpoint): ele
existe para dar um número honesto, e só serve para isso enquanto ninguém olhar para ele.
"""

DATES_SPREAD = """\
- **Datas:** metade das datas que não são de nascimento tem o ano sorteado entre 1930 e 2026,
  para que "ano antigo" não vire sinônimo de "data de nascimento"."""

DATES_V1 = """\
- **Datas (limitação desta versão):** as datas que não são de nascimento são quase todas recentes,
  e a maioria das datas antigas é de nascimento. Um modelo treinado aqui aprende o atalho
  "ano antigo = nascimento"; a próxima versão sorteia o ano dessas datas para quebrar isso."""

NO_TEST_SECTION = """\
## Teste

O teste do projeto (300 textos revisados à mão) não é publicado aqui.
"""


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    lines = (json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fill(template: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    leftover = re.findall(r"\{[A-Z_]+\}", template)
    if leftover:
        raise ValueError(f"marcadores sem valor no card: {leftover}")
    return template


def mentions(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        for label, spans in row["output"]["entities"].items():
            counts[label] = counts.get(label, 0) + len(spans)
    return counts


def prepare_model(adapter: Path, merged: Path, out: Path, user: str) -> None:
    if not (merged / "model.safetensors").exists():
        raise SystemExit(f"{merged} não tem o modelo mesclado: rode antes scripts/merge_lora.py")
    shutil.copytree(merged, out)
    (out / "adapter").mkdir()
    for name in ADAPTER_FILES:
        shutil.copy(adapter / name, out / "adapter" / name)
    card = (DOCS / "model_card.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(fill(card, {"HF_USER": user}), encoding="utf-8")
    (out / "NOTICE").write_text(MODEL_NOTICE, encoding="utf-8")


def prepare_dataset(data: Path, test: Path | None, out: Path, user: str) -> None:
    out.mkdir(parents=True)
    splits = {
        "train": read_jsonl(data / "train.jsonl"),
        "validation": read_jsonl(data / "val.jsonl"),
    }
    if test is not None:
        # Só input/output, como no treino: o meta (uid, fonte) muda o esquema e não ajuda ninguém.
        splits["test"] = [{"input": r["input"], "output": r["output"]} for r in read_jsonl(test)]
    for split, rows in splits.items():
        write_jsonl(out / f"{split}.jsonl", rows)

    stats = json.loads((data / "stats.json").read_text(encoding="utf-8"))
    train_val = splits["train"] + splits["validation"]
    counts = sorted(mentions(train_val).items(), key=lambda item: -item[1])
    split_rows = [
        f"| `{split}.jsonl` | {len(rows):,} | {sum(mentions(rows).values()):,} |".replace(",", ".")
        for split, rows in splits.items()
    ]
    # O teste tem um rótulo a mais (processo_cnj), então vai numa config própria: o visualizador do
    # Hugging Face exige o mesmo esquema em todos os splits de uma config.
    configs = "\n".join(
        ["  - config_name: default", "    data_files:"]
        + [
            f"      - split: {split}\n        path: {split}.jsonl"
            for split in splits
            if split != "test"
        ]
        + (
            [
                "  - config_name: test",
                "    data_files:",
                "      - split: test",
                "        path: test.jsonl",
            ]
            if "test" in splits
            else []
        )
    )
    values = {
        "CONFIGS": configs,
        "SPLITS_TABLE": "\n".join(
            ["| Arquivo | Textos | Entidades |", "|---|---|---|", *split_rows]
        ),
        "LABELS_TABLE": "\n".join(
            ["| Rótulo | Menções |", "|---|---|"]
            + [f"| `{label}` | {n:,} |".replace(",", ".") for label, n in counts if n]
        ),
        "CORRUPTED": stats["ids_corrompidos"],
        "NEGATIVES": stats["negativos"].split(" (")[1].rstrip(")"),
        "TEST_SECTION": (TEST_SECTION if test is not None else NO_TEST_SECTION).rstrip("\n"),
        # Só os dados v2 (`spread_date_years`) registram as datas sorteadas no stats.json.
        "DATES": DATES_SPREAD if "datas_com_ano_novo" in stats else DATES_V1,
        "HF_USER": user,  # por último: as seções acima também usam {HF_USER}
    }
    card = (DOCS / "dataset_card.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(fill(card, values), encoding="utf-8")
    (out / "NOTICE").write_text(DATASET_NOTICE, encoding="utf-8")


def prepare_space(out: Path, user: str) -> None:
    """A demo: os arquivos de space/, com o usuário no lugar do marcador {HF_USER}."""
    out.mkdir(parents=True)
    for name in ("app.py", "requirements.txt", "README.md"):
        text = (Path("space") / name).read_text(encoding="utf-8")
        (out / name).write_text(text.replace("{HF_USER}", user), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--hf-user", required=True, help="usuário ou organização no Hugging Face")
    parser.add_argument("--adapter", type=Path, default=Path("data/runs/brgliner-lora-v1/best"))
    parser.add_argument("--merged", type=Path, help="padrão: <adapter>/../merged")
    parser.add_argument(
        "--data", type=Path, default=Path("data/synthetic"), help="os dados do treino do modelo"
    )
    parser.add_argument("--with-test", action="store_true", help="inclui data/test/test.jsonl")
    parser.add_argument("--out", type=Path, default=Path("data/release"))
    args = parser.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    merged = args.merged or args.adapter.parent / "merged"
    prepare_model(args.adapter, merged, args.out / "model", args.hf_user)
    test = Path("data/test/test.jsonl") if args.with_test else None
    prepare_dataset(args.data, test, args.out / "dataset", args.hf_user)
    prepare_space(args.out / "space", args.hf_user)

    for folder in ("model", "dataset", "space"):
        files = sorted(p for p in (args.out / folder).rglob("*") if p.is_file())
        total = sum(p.stat().st_size for p in files) / 1e6
        print(f"{args.out / folder}: {len(files)} arquivos, {total:,.1f} MB")
        for path in files:
            print(f"  {path.relative_to(args.out / folder)}")


if __name__ == "__main__":
    main()
