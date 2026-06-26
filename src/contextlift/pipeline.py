"""Adaptive transcription pipeline = ASR backend + contextual corrector."""
from __future__ import annotations

from dataclasses import dataclass

from .asr.base import ASRBackend
from .bias.corrector import ContextualCorrector, CorrectionResult


@dataclass
class Transcription:
    utterance_id: str
    raw: str            # backend hypothesis, no adaptation
    adapted: str        # after contextual biasing
    correction: CorrectionResult


class AdaptivePipeline:
    def __init__(self, backend: ASRBackend, corrector: ContextualCorrector):
        self.backend = backend
        self.corrector = corrector

    def run(self, utterance_id: str, audio_path: str | None = None) -> Transcription:
        raw = self.backend.transcribe(utterance_id, audio_path)
        corr = self.corrector.correct(raw)
        return Transcription(utterance_id=utterance_id, raw=raw, adapted=corr.text, correction=corr)
