"""Text normalization for French ASR scoring and contextual biasing.

Normalization is deliberately conservative and explicit: ASR evaluation is
sensitive to how text is canonicalized, so every rule applied here is visible
and configurable rather than hidden inside a regex soup.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_PUNCT_RE = re.compile(r"[^\w\s'’\-]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")
# French elisions are split so that "l'amoxicilline" -> ["l", "amoxicilline"].
_APOSTROPHE_RE = re.compile(r"['’]")


@dataclass(frozen=True)
class NormConfig:
    lower: bool = True
    strip_accents: bool = True
    split_elisions: bool = True
    remove_punct: bool = True


def strip_accents(text: str) -> str:
    """Remove diacritics (é -> e, ç -> c) using NFD decomposition."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize(text: str, cfg: NormConfig | None = None) -> str:
    cfg = cfg or NormConfig()
    out = text
    if cfg.lower:
        out = out.lower()
    if cfg.split_elisions:
        out = _APOSTROPHE_RE.sub("' ", out)
    if cfg.remove_punct:
        out = _PUNCT_RE.sub(" ", out)
        out = out.replace("'", " ")
    if cfg.strip_accents:
        out = strip_accents(out)
    out = _WS_RE.sub(" ", out).strip()
    return out


def tokenize(text: str, cfg: NormConfig | None = None) -> list[str]:
    norm = normalize(text, cfg)
    return [t for t in norm.split(" ") if t]
