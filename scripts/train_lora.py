"""Fase 5: fine-tuning LoRA do checkpoint base da Fastino com o dataset sintético da fase 2.

Uso (com o .venv ativado):
    python scripts/train_lora.py --name smoke --max-steps 20 --eval-steps 10 --val-limit 50
    python scripts/train_lora.py --name v1                     # treino completo
    python scripts/train_lora.py --name v1 --wandb             # + Weights & Biases (wandb login)

Grava em data/runs/<nome>/:
    best/                 o adapter com maior F1 exato na validação (é este que vai para o teste)
    final/                o adapter do último passo
    training_config.json  todos os hiperparâmetros usados
    resumo.json           histórico das avaliações na validação

O teste congelado NÃO é lido aqui. Ele só entra no fim, uma vez, com o `predict_baseline.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from brgliner_data.finetune import examples_from_records, load_records, make_compute_metrics

BASE_MODEL = "fastino/gliner2-privacy-filter-PII-multi"


def is_cached(repo_id: str) -> bool:
    """O modelo já está no cache do Hugging Face? Olha a pasta direto, sem importar a biblioteca."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    snapshots = cache / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    return any(snapshots.glob("*/model.safetensors"))


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="nome da rodada (pasta em data/runs/)")
    parser.add_argument("--train", type=Path, default=Path("data/synthetic/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/synthetic/val.jsonl"))
    parser.add_argument("--prompts", choices=["rotulo", "descricao"], default="descricao")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=-1, help="-1 = definido pelas épocas")
    # Lote 4 × acumulação 2 = lote efetivo 8. Lote 8 direto passa dos 8 GB da RTX 5050: o driver do
    # Windows não dá erro, transborda para a RAM e cada passo fica ~200× mais lento (0,2 s → 40 s).
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4, help="LR dos pesos LoRA")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--patience", type=int, default=4, help="avaliações sem melhora → para")
    parser.add_argument("--val-limit", type=int, default=0, help="usar só N textos da validação")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true", help="registrar no Weights & Biases")
    args = parser.parse_args()

    # Com o checkpoint já no cache, não consulta o Hugging Face: a biblioteca checa atualizações a
    # cada carga, e o site devolve 429 (muitas requisições) depois de várias rodadas seguidas.
    # Tem de vir ANTES de importar huggingface_hub/gliner2: elas leem HF_HUB_OFFLINE na importação.
    if is_cached(BASE_MODEL):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    from gliner2 import GLiNER2
    from gliner2.training import GLiNER2Trainer, TrainingConfig

    out = Path("data/runs") / args.name
    if (out / "best").exists():
        raise SystemExit(f"{out} já tem um treino; escolha outro --name")

    train = load_records(args.train, args.prompts)
    val = load_records(args.val, args.prompts)
    if args.val_limit:
        val = val[: args.val_limit]
    val_examples = examples_from_records(val)
    print(f"treino: {len(train)} textos · validação: {len(val)} · prompts: {args.prompts}")

    config = TrainingConfig(
        output_dir=str(out),
        experiment_name=args.name,
        num_epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        task_lr=args.lr,
        warmup_ratio=0.1,
        scheduler_type="linear",
        bf16=True,  # a RTX 5050 (Blackwell) suporta; mais estável que fp16
        fp16=False,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_best=True,
        metric_for_best="eval_f1",
        greater_is_better=True,
        early_stopping=True,
        early_stopping_patience=args.patience,
        save_total_limit=2,
        logging_steps=25,
        seed=args.seed,
        use_lora=True,
        lora_r=args.lora_r,
        lora_alpha=2.0 * args.lora_r,
        save_adapter_only=True,
        report_to_wandb=args.wandb,
        wandb_project="brazilian-gliner" if args.wandb else None,
        wandb_run_name=args.name if args.wandb else None,
        num_workers=2,
    )

    model = GLiNER2.from_pretrained(BASE_MODEL)
    trainer = GLiNER2Trainer(
        model=model,
        config=config,
        compute_metrics=make_compute_metrics(val_examples, args.prompts),
    )
    started = time.perf_counter()
    result = trainer.train(train_data=train, eval_data=val)
    minutes = (time.perf_counter() - started) / 60

    history = [
        {
            k: v
            for k, v in m.items()
            if k.startswith("eval_f1") or k in ("step", "eval_leak", "eval_loss")
        }  # fmt: skip
        for m in trainer.eval_metrics_history
    ]
    summary = {
        "name": args.name,
        "base_model": BASE_MODEL,
        "prompts": args.prompts,
        "minutes": round(minutes, 1),
        "best_eval_f1": trainer.best_metric,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available()
        else None,
        "history": history,
        "result": {k: v for k, v in result.items() if isinstance(v, int | float | str)},
    }
    (out / "resumo.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n{minutes:.1f} min · melhor F1 na validação: {trainer.best_metric:.4f}")
    for row in history:
        print(f"  passo {row['step']:>5}  F1 {row.get('eval_f1', 0):.4f}  "
              f"IDs {row.get('eval_f1_ids', 0):.4f}  gen {row.get('eval_f1_gen', 0):.4f}  "
              f"vazamento {row.get('eval_leak', 0):.4f}")  # fmt: skip
    print(f"→ {out / 'best'}")


if __name__ == "__main__":
    main()
