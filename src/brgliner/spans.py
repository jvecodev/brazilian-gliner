"""O formato de saída comum a todas as camadas (regex, modelo, fusão)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Span:
    """Um trecho sensível: `text == texto_original[start:end]`."""

    start: int
    end: int
    label: str
    text: str
    score: float = 1.0
    # True/False: o DV confere ou não; None: o rótulo não tem DV (person, placa, cep…).
    checksum_valid: bool | None = None

    def overlaps(self, other: Span) -> bool:
        """True se os dois trechos compartilham pelo menos 1 caractere."""
        return self.start < other.end and other.start < self.end
