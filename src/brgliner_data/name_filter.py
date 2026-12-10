"""Filtro de nomes vazados: acha nomes de pessoa que ficaram SEM rótulo no texto.

O LLM às vezes escreve um nome por extenso ("aqui é o João") em vez de {PERSON_1}, e o LeNER-Br
tem nomes que o corpus não anotou. Um nome sem rótulo ensinaria o modelo que nomes não são
sensíveis, então o texto inteiro é descartado (decisões 19 e 28).

Quem procura os nomes é o próprio checkpoint base da Fastino, em zero-shot, com threshold baixo:
na dúvida, descarta, porque jogar um texto fora é barato.
"""

from __future__ import annotations

from collections.abc import Sequence

from brgliner.spans import Span

BASE_MODEL = "fastino/gliner2-privacy-filter-PII-multi"


# Papéis que o modelo confunde com nome no threshold baixo ("Atendente: bom dia!").
ROLE_WORDS = {"atendente", "cliente", "servidor", "servidora", "responsável", "usuário",
              "usuária", "paciente", "consumidor", "consumidora", "titular", "senhor", "senhora",
              "doutor", "doutora", "dr.", "dra.", "sr.", "sra.", "o", "a"}  # fmt: skip


def _looks_like_name(text: str) -> bool:
    """Descarta falsos alarmes do threshold baixo: papéis ("atendente", "Cliente") e códigos
    ("OG025155729BR", com dígito). O custo: um "joão" em minúsculas passa."""
    if any(c.isdigit() for c in text) or not any(c.isupper() for c in text):
        return False
    return not all(word in ROLE_WORDS for word in text.lower().split())


def unlabeled(detected: Sequence[dict], spans: Sequence[Span]) -> list[str]:
    """Nomes detectados que não se sobrepõem a nenhum span nosso (de qualquer rótulo).

    Sobreposição com qualquer rótulo conta: "Castro Alves" dentro de "Rua Castro Alves, 42" é
    parte do endereço, não um nome solto.
    """
    return [
        d["text"]
        for d in detected
        if _looks_like_name(d["text"])
        and not any(d["start"] < s.end and s.start < d["end"] for s in spans)
    ]


class NameLeakFilter:
    """Carrega o modelo base uma vez e verifica textos em lote."""

    def __init__(
        self,
        model_name: str = BASE_MODEL,
        threshold: float = 0.3,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        import torch
        from gliner2 import AutoExtractor

        self.threshold = threshold
        self.batch_size = batch_size
        self.model = AutoExtractor.from_pretrained(model_name)
        self.model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.eval()

    def extract(
        self, texts: Sequence[str], labels: Sequence[str], threshold: float | None = None
    ) -> list[dict[str, list[dict]]]:
        """Zero-shot do modelo base: para cada texto, {rótulo: [{text, start, end, confidence}]}."""
        import torch

        with torch.inference_mode():
            results = self.model.batch_extract_entities(
                list(texts),
                list(labels),
                threshold=self.threshold if threshold is None else threshold,
                include_spans=True,
                include_confidence=True,
                batch_size=self.batch_size,
            )
        return [result["entities"] for result in results]

    def leaks(self, texts: Sequence[str], spans: Sequence[Sequence[Span]]) -> list[list[str]]:
        """Para cada texto, a lista de nomes vazados (vazia = texto aprovado)."""
        return [
            unlabeled(entities.get("person", []), text_spans)
            for entities, text_spans in zip(self.extract(texts, ["person"]), spans, strict=True)
        ]
