"""A camada do modelo: GLiNER2 + adapter LoRA → spans com rótulo e confiança.

O modelo foi treinado com textos de até ~200 palavras (95% com até 128). Ele não corta textos
longos sozinho: leria um contrato de 10 páginas de uma vez, num tamanho que nunca viu no treino,
gastando memória ao quadrado. Por isso o texto é lido em **janelas** de palavras que se sobrepõem:

    janela 1: palavras   0-150        cada janela é "dona" do miolo dela; na sobreposição,
    janela 2: palavras 120-270        metade fica com a janela da esquerda, metade com a da direita

Um span só é aceito da janela que é dona do seu início. Como a sobreposição (30 palavras) tem o
dobro do maior span possível (`MAX_SPAN_WORDS`), quem começa no miolo de uma janela também termina
dentro dela: nenhum CPF é cortado ao meio e nenhum é contado duas vezes.

O resultado ainda pode ter sobreposições entre rótulos (o mesmo número como `cpf` e `cnh`): quem
decide é a fusão com a regex, não esta camada.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from brgliner.labels import DESCRIPTIONS, MAX_SPAN_WORDS, MODEL_LABELS
from brgliner.spans import Span

_WORD = re.compile(r"\S+")

DEFAULT_THRESHOLD = 0.5
"""Decisão 45: o mesmo threshold da validação no treino. A calibração por rótulo é a fase 6."""


class Extractor(Protocol):
    """O pedaço da API da gliner2 que usamos (permite testar com um modelo falso, sem GPU)."""

    def batch_extract_entities(
        self, texts: list[str], entity_types: Any, **kwargs: Any
    ) -> list[dict]: ...


@dataclass(frozen=True, slots=True)
class Window:
    """Um pedaço do texto. `start:end` é o que o modelo lê; `own_start:own_end` é o miolo."""

    start: int
    end: int
    own_start: int
    own_end: int


def windows(text: str, size: int = 150, overlap: int = 30) -> list[Window]:
    """Divide `text` em janelas de `size` palavras, com `overlap` palavras em comum entre vizinhas.

    Os miolos cobrem o texto inteiro, sem buraco e sem repetição. Texto curto = uma janela só.
    """
    if overlap < 2 * MAX_SPAN_WORDS:
        raise ValueError(f"overlap precisa de ≥ {2 * MAX_SPAN_WORDS} palavras (2 × maior span)")
    if size <= overlap:
        raise ValueError("size precisa ser maior que overlap")
    words = [m.span() for m in _WORD.finditer(text)]
    if len(words) <= size:
        return [Window(0, len(text), 0, len(text))]

    half, step = overlap // 2, size - overlap
    firsts = list(range(0, len(words) - overlap, step))
    result = []
    for k, first in enumerate(firsts):
        last = min(first + size, len(words))  # exclusivo
        is_first, is_last = k == 0, k == len(firsts) - 1
        own_start = 0 if is_first else words[first + half][0]
        own_end = len(text) if is_last else words[first + size - half][0]
        result.append(Window(words[first][0], words[last - 1][1], own_start, own_end))
    return result


class Model:
    """GLiNER2 com o adapter do brgliner. Prevê os rótulos de `MODEL_LABELS` (tudo menos o
    `processo_cnj`, que fica só com a regex)."""

    def __init__(
        self,
        extractor: Extractor,
        threshold: float | Mapping[str, float] = DEFAULT_THRESHOLD,
        *,
        batch_size: int = 8,
        window_words: int = 150,
        overlap_words: int = 30,
    ) -> None:
        self.extractor = extractor
        self.labels = MODEL_LABELS
        self.thresholds = self._thresholds(threshold)
        self.batch_size = batch_size
        self.window_words = window_words
        self.overlap_words = overlap_words
        # O modelo foi treinado vendo a descrição de cada rótulo, então a inferência também vê.
        self.entity_types = {label: DESCRIPTIONS[label] for label in self.labels}

    def _thresholds(self, threshold: float | Mapping[str, float]) -> dict[str, float]:
        if isinstance(threshold, Mapping):
            unknown = set(threshold) - set(self.labels)
            if unknown:
                raise ValueError(f"rótulos que o modelo não prevê: {sorted(unknown)}")
            return {label: threshold.get(label, DEFAULT_THRESHOLD) for label in self.labels}
        return dict.fromkeys(self.labels, float(threshold))

    @classmethod
    def from_pretrained(cls, path: str, device: str | None = None, **kwargs: Any) -> Model:
        """Carrega de uma pasta local ou de um repositório do Hugging Face.

        Serve tanto para o adapter (`data/runs/<nome>/best`, que baixa o modelo base sozinho)
        quanto para um modelo já mesclado. `device=None` usa a GPU se houver.
        """
        import torch
        from gliner2 import AutoExtractor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        extractor = AutoExtractor.from_pretrained(path)
        extractor.to(device).eval()
        return cls(extractor, **kwargs)

    def predict(self, text: str) -> list[Span]:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: Sequence[str]) -> list[list[Span]]:
        """Spans acima do threshold de cada rótulo, com posições no texto original."""
        jobs = [
            (i, w)
            for i, text in enumerate(texts)
            for w in windows(text, self.window_words, self.overlap_words)
        ]
        results = self._extract([texts[i][w.start : w.end] for i, w in jobs])

        found: list[list[Span]] = [[] for _ in texts]
        for (i, w), result in zip(jobs, results, strict=True):
            for label, entities in result["entities"].items():
                for e in entities:
                    start, end = w.start + e["start"], w.start + e["end"]
                    score = float(e["confidence"])
                    if score < self.thresholds[label] or not w.own_start <= start < w.own_end:
                        continue
                    found[i].append(Span(start, end, label, texts[i][start:end], score))
        return [sorted(spans, key=lambda s: (s.start, s.end, s.label)) for spans in found]

    def _extract(self, pieces: list[str]) -> list[dict]:
        if not pieces:
            return []
        import torch

        with torch.inference_mode():
            return self.extractor.batch_extract_entities(
                pieces,
                self.entity_types,
                threshold=min(self.thresholds.values()),
                include_spans=True,
                include_confidence=True,
                batch_size=self.batch_size,
            )
