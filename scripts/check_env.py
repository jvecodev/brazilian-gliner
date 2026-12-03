"""Verifica o ambiente da fase 0.

Uso (com o .venv ativado):
    python scripts/check_env.py            # Python, PyTorch, CUDA e GPU
    python scripts/check_env.py --model    # + modelo base e exemplo zero-shot
"""

from __future__ import annotations

import argparse
import platform
import sys
import time

BASE_MODEL = "fastino/gliner2-privacy-filter-PII-multi"

EXAMPLE = (
    "Eu, Maria Souza, inscrita no CPF 123.456.789-09 e RG 12.345.678-9, CNH 04512345678, "
    "residente na Rua das Flores, 42, São Paulo. Contato: (11) 91234-5678, maria@exemplo.com.br."
)
# Mistura rótulos que o modelo já conhece (person, address…) com rótulos brasileiros que ele
# nunca viu no treino (cpf, rg, cnh): é a lacuna que o fine-tuning vai cobrir.
LABELS = ["person", "cpf", "rg", "cnh", "address", "phone_number", "email"]


def check_python() -> bool:
    ok = sys.version_info >= (3, 12)
    mark = "✅" if ok else "⚠️ (mínimo 3.12)"
    print(f"Python {platform.python_version()} {mark}")
    return ok


def check_torch() -> bool:
    import torch

    print(f"PyTorch {torch.__version__} | compilado para CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("❌ CUDA indisponível: confira o driver NVIDIA no Windows e o extra cu130")
        return False

    major, minor = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info()
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | compute capability {major}.{minor} | "
        f"VRAM livre {free / 2**30:.1f} de {total / 2**30:.1f} GiB"
    )

    # Uma multiplicação de matrizes em bf16 prova que os kernels CUDA rodam nesta arquitetura.
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    _ = x @ x  # aquecimento: a primeira chamada inclui a inicialização do cuBLAS
    torch.cuda.synchronize()
    start = time.perf_counter()
    _ = x @ x
    torch.cuda.synchronize()
    print(f"✅ matmul bf16 4096×4096 em {(time.perf_counter() - start) * 1000:.1f} ms")
    return True


def check_model(use_cuda: bool) -> bool:
    from gliner2 import AutoExtractor

    print(f"\nCarregando {BASE_MODEL} (≈1,2 GB no primeiro uso)…")
    model = AutoExtractor.from_pretrained(BASE_MODEL)
    if use_cuda:
        model.to("cuda")
    model.eval()

    start = time.perf_counter()
    result = model.extract_entities(EXAMPLE, LABELS, threshold=0.5, include_confidence=True)
    elapsed = (time.perf_counter() - start) * 1000

    print(f"\nTexto: {EXAMPLE}\n")
    for label, items in result["entities"].items():
        found = ", ".join(f"{i['text']!r} ({i['confidence']:.2f})" for i in items) or "—"
        print(f"  {label:<13} {found}")
    print(f"\n✅ inferência em {elapsed:.0f} ms ({'GPU' if use_cuda else 'CPU'})")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", action="store_true", help="baixa o modelo base e roda um exemplo"
    )
    args = parser.parse_args()

    check_python()
    has_cuda = check_torch()
    if args.model:
        check_model(use_cuda=has_cuda)
    return 0 if has_cuda else 1


if __name__ == "__main__":
    sys.exit(main())
