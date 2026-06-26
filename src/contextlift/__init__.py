"""ContextLift-WER: text-only contextual adaptation for European-language ASR.

Public surface:
    >>> from contextlift import Glossary, ContextualCorrector
    >>> g = Glossary(["amoxicilline", "tachycardie"])
    >>> ContextualCorrector(g).correct("on prescrit de l amoxi siline").text
    'on prescrit de l amoxicilline'
"""
from .bias.corrector import ContextualCorrector, CorrectorConfig
from .bias.glossary import Glossary
from .config import ExperimentConfig
from .eval import run_eval, write_report
from .metrics.wer import cer, wer
from .pipeline import AdaptivePipeline

__version__ = "0.1.0"
__all__ = [
    "ContextualCorrector",
    "CorrectorConfig",
    "Glossary",
    "ExperimentConfig",
    "AdaptivePipeline",
    "run_eval",
    "write_report",
    "wer",
    "cer",
]
