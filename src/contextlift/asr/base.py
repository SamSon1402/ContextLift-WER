"""ASR backend protocol.

The pipeline depends only on this protocol, so the contextual-adaptation logic
is fully decoupled from the acoustic model. Backends:
  * ReplayBackend     - deterministic, offline; replays recorded hypotheses.
  * WhisperBackend    - real audio transcription via faster-whisper.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ASRBackend(Protocol):
    name: str

    def transcribe(self, utterance_id: str, audio_path: str | None = None) -> str:
        """Return a raw (un-adapted) hypothesis for an utterance."""
        ...
