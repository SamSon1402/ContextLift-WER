"""Concrete ASR backends."""
from __future__ import annotations

from pathlib import Path


class ReplayBackend:
    """Replays recorded generic-engine hypotheses for fully offline, deterministic eval.

    This is what lets a reviewer run the whole benchmark with no GPU, no model
    download and no audio: the recorded `generic_hypothesis` field stands in for
    a generic ASR engine's output, and the contextual-adaptation layer — the
    actual contribution — runs on top of it exactly as it would in production.
    """

    name = "replay"

    def __init__(self, hypotheses: dict[str, str]):
        self._hyps = hypotheses

    def transcribe(self, utterance_id: str, audio_path: str | None = None) -> str:
        if utterance_id not in self._hyps:
            raise KeyError(f"no recorded hypothesis for utterance {utterance_id!r}")
        return self._hyps[utterance_id]


class WhisperBackend:
    """Real audio transcription via faster-whisper, with text-context biasing.

    Whisper natively accepts a textual `initial_prompt`; we feed the domain
    glossary in as that prompt, which is itself a (shallow) form of text-only
    contextual biasing. The symbolic corrector then runs on the output to catch
    what the prompt alone misses.
    """

    name = "whisper"

    def __init__(self, model_size: str = "small", device: str = "auto", initial_prompt: str | None = None):
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:  # pragma: no cover - optional heavy dep
            raise ImportError(
                "WhisperBackend needs faster-whisper. Install with "
                "`pip install contextlift[whisper]`."
            ) from exc
        self.model = WhisperModel(model_size, device=device)
        self.initial_prompt = initial_prompt

    def transcribe(self, utterance_id: str, audio_path: str | None = None) -> str:  # pragma: no cover
        if audio_path is None or not Path(audio_path).exists():
            raise FileNotFoundError(f"audio not found for utterance {utterance_id!r}: {audio_path}")
        segments, _ = self.model.transcribe(
            audio_path, language="fr", initial_prompt=self.initial_prompt
        )
        return " ".join(seg.text.strip() for seg in segments).strip()
