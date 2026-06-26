"""Contextual biasing as on-the-fly hypothesis correction.

Given an ASR hypothesis and a domain glossary, we slide a variable-width window
over the tokens and, where a span *sounds like* a glossary term strongly enough,
rewrite it to the canonical term. Longer spans are preferred so that a term that
was split across several tokens ("amoxi siline" -> "amoxicilline") is recovered
as a unit.

Two guards keep precision high:
  * a frequency guard (`PROTECTED`) so common French words are never rewritten;
  * a margin guard so we only rewrite when the match clearly beats the span's
    own self-similarity — i.e. when the term genuinely improves the hypothesis.

This is the symbolic, audio-free path that runs anywhere. The neural equivalent
that biases the acoustic encoder directly lives in `bias/adapter.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..text.normalize import normalize
from .glossary import Glossary

# A small high-frequency French stopword set. Spans that are a single one of
# these are never rewritten, which removes almost all false positives.
PROTECTED = {
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "a", "au",
    "aux", "ce", "cette", "ces", "il", "elle", "on", "nous", "vous", "ils",
    "je", "tu", "se", "sa", "son", "ses", "mon", "ma", "mes", "que", "qui",
    "dans", "sur", "sous", "pour", "par", "avec", "sans", "mais", "donc",
    "est", "sont", "etre", "avoir", "fait", "plus", "tres", "pas", "ne",
    "selon", "apres", "avant", "deux", "trois", "depuis", "aussi", "rien",
    "quel", "quelle", "votre", "vos", "notre", "nos", "leur", "leurs",
    # single-letter elision remnants ("l'amoxicilline" -> "l", "amoxicilline")
    "l", "d", "j", "m", "t", "s", "c", "n", "qu",
}


@dataclass
class Rewrite:
    span: str
    replacement: str
    score: float
    via: str


@dataclass
class CorrectionResult:
    text: str
    rewrites: list[Rewrite] = field(default_factory=list)


@dataclass
class CorrectorConfig:
    accept_threshold: float = 0.80   # min match score to rewrite
    margin: float = 0.04             # match must beat span self-score by this
    max_span: int | None = None      # window width; defaults to glossary max


class ContextualCorrector:
    def __init__(self, glossary: Glossary, cfg: CorrectorConfig | None = None):
        self.glossary = glossary
        self.cfg = cfg or CorrectorConfig()
        # A k-word term can be split into more tokens than it has words
        # ("amoxicilline" -> "amoxi siline"), so the window must be wider than
        # the glossary's max term length. Default to at least 3.
        self._max_span = self.cfg.max_span or max(glossary.max_span + 2, 3)

    def _self_score(self, span_norm: str) -> float:
        """How well the span already matches *some* glossary term unchanged.

        If the span is already an exact term, self_score == 1.0 and the margin
        guard prevents a pointless rewrite.
        """
        best = 0.0
        for term in self.glossary.terms:
            if span_norm == term.norm:
                return 1.0
        return best

    def correct(self, hypothesis: str) -> CorrectionResult:
        tokens = hypothesis.split()
        out: list[str] = []
        rewrites: list[Rewrite] = []
        i = 0
        while i < len(tokens):
            chosen: tuple[int, Rewrite] | None = None
            # prefer longer spans first
            for n in range(min(self._max_span, len(tokens) - i), 0, -1):
                span_tokens = tokens[i : i + n]
                span_surface = " ".join(span_tokens)
                span_norm = normalize(span_surface)
                if n == 1 and span_norm in PROTECTED:
                    continue
                # A multi-word span must not begin or end on a stopword, otherwise
                # it swallows an article ("du para cétamol" -> "paracétamol" would
                # delete "du"). Only the content core may be rewritten.
                if n > 1:
                    edges = span_norm.split()
                    if edges[0] in PROTECTED or edges[-1] in PROTECTED:
                        continue
                if len(span_norm.replace(" ", "")) < 3:
                    continue
                match = self.glossary.best_match(span_surface)
                if match is None:
                    continue
                already = self._self_score(span_norm)
                if match.score >= self.cfg.accept_threshold and match.score >= already + self.cfg.margin:
                    chosen = (
                        n,
                        Rewrite(span=span_surface, replacement=match.term, score=match.score, via=match.via),
                    )
                    break
            if chosen is not None:
                n, rw = chosen
                out.append(rw.replacement)
                rewrites.append(rw)
                i += n
            else:
                out.append(tokens[i])
                i += 1
        return CorrectionResult(text=" ".join(out), rewrites=rewrites)
