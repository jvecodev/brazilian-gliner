"""brgliner: detecção e anonimização de dados sensíveis brasileiros.

from brgliner import Anonymizer, Detector

detector = Detector.from_pretrained("data/runs/brgliner-lora-v1/best")
spans = detector.detect(texto)
Anonymizer("mask").apply(texto, spans)
"""

from importlib.metadata import version

from brgliner.anonymize import Anonymizer
from brgliner.detector import Detector
from brgliner.spans import Span

__version__ = version("brgliner")
__all__ = ["Anonymizer", "Detector", "Span", "__version__"]
