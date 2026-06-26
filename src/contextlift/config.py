"""Experiment configuration.

Every run is fully described by a YAML file: the domain, the glossary, the eval
set, the corrector thresholds and the backend. That single artifact is what
makes a result reproducible — change nothing else and you get the same number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .bias.corrector import CorrectorConfig


@dataclass
class ExperimentConfig:
    name: str
    domain: str
    glossary_path: str
    eval_path: str
    backend: str = "replay"           # replay | whisper
    whisper_model: str = "small"
    seed: int = 1337
    corrector: CorrectorConfig = field(default_factory=CorrectorConfig)

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        root = Path(path).resolve().parent.parent  # configs/ -> project root
        corr = raw.get("corrector", {}) or {}
        return cls(
            name=raw["name"],
            domain=raw["domain"],
            glossary_path=str((root / raw["glossary_path"]).resolve()),
            eval_path=str((root / raw["eval_path"]).resolve()),
            backend=raw.get("backend", "replay"),
            whisper_model=raw.get("whisper_model", "small"),
            seed=int(raw.get("seed", 1337)),
            corrector=CorrectorConfig(
                accept_threshold=float(corr.get("accept_threshold", 0.80)),
                margin=float(corr.get("margin", 0.04)),
                max_span=corr.get("max_span"),
            ),
        )
