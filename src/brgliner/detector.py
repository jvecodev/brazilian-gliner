"""O detector: regex + modelo + fusão numa chamada só.

    detector = Detector.from_pretrained("data/runs/brgliner-lora-v1/best")
    detector.detect("Eu, Maria Souza, CPF 529.982.247-25…")   # → [Span(...), Span(...)]

Sem modelo (`Detector.regex_only()`), sobram a regex e o DV: não baixa nada nem precisa de GPU,
mas não acha nome, endereço, data de nascimento nem números sem formato ou palavra-chave.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from brgliner.fusion import fuse
from brgliner.model import DEFAULT_THRESHOLD, Model
from brgliner.propagate import propagate, trim_names
from brgliner.spans import Span


class Detector:
    def __init__(self, model: Model | None = None) -> None:
        self.model = model

    @classmethod
    def from_pretrained(
        cls,
        path: str,
        *,
        device: str | None = None,
        threshold: float | Mapping[str, float] = DEFAULT_THRESHOLD,
        **model_kwargs: Any,
    ) -> Detector:
        """Carrega o modelo (pasta local ou repositório do Hugging Face) e monta o detector."""
        return cls(Model.from_pretrained(path, device=device, threshold=threshold, **model_kwargs))

    @classmethod
    def regex_only(cls) -> Detector:
        """Só regex + DV: leve e sem modelo, mas cego para nomes, endereços e contexto."""
        return cls(None)

    def detect(self, text: str) -> list[Span]:
        """Os trechos sensíveis de `text`, sem sobreposição e ordenados pela posição."""
        return self.detect_batch([text])[0]

    def detect_batch(self, texts: Sequence[str]) -> list[list[Span]]:
        """Como `detect`, mas passa os textos pelo modelo em lotes (bem mais rápido na GPU)."""
        if self.model is None:
            return [combine(text, []) for text in texts]
        predictions = self.model.predict_batch(texts)
        return [combine(text, spans) for text, spans in zip(texts, predictions, strict=True)]


def combine(text: str, model_spans: Sequence[Span]) -> list[Span]:
   
    return propagate(text, trim_names(fuse(text, model_spans)))
