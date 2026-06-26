"""Glossary index: maps a domain vocabulary onto phonetic keys for matching.

This is the "text-only adaptation" surface of the system. A domain is described
purely by a list of terms (a glossary file). No audio, no fine-tuning — exactly
the adaptation contract the engine exposes to users.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..phonetics.fr import phrase_key
from ..text.normalize import normalize


def _lev_ratio(a: str, b: str) -> float:
    """Normalized similarity in [0, 1] based on Levenshtein distance."""
    if not a and not b:
        return 1.0
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    dist = prev[m]
    return 1.0 - dist / max(n, m)


@dataclass
class Term:
    surface: str          # canonical surface form, e.g. "amoxicilline"
    norm: str             # normalized form used for comparison
    key: str              # phonetic key
    n_words: int          # word count of the canonical term


@dataclass
class Match:
    term: str
    score: float
    via: str              # "phonetic" or "lexical"


class Glossary:
    def __init__(self, terms: list[str]):
        self.terms: list[Term] = []
        for surface in terms:
            surface = surface.strip()
            if not surface:
                continue
            norm = normalize(surface)
            self.terms.append(
                Term(
                    surface=surface,
                    norm=norm,
                    key=phrase_key(surface),
                    n_words=len(norm.split()),
                )
            )

    @classmethod
    def from_file(cls, path: str | Path) -> "Glossary":
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        terms = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
        return cls(terms)

    @property
    def max_span(self) -> int:
        return max((t.n_words for t in self.terms), default=1)

    def best_match(self, span_surface: str) -> Match | None:
        """Best glossary term for a candidate span (a 1..n word window).

        We score each term on two channels and keep the stronger:
          * phonetic — did the span *sound* like the term?
          * lexical  — is the span a near-spelling of the term?
        Two channels matter because some errors are acoustic (phonetic wins)
        and some are spelling drops like a missing double letter (lexical wins).
        """
        span_norm = normalize(span_surface)
        if not span_norm:
            return None
        span_key = phrase_key(span_surface)
        best: Match | None = None
        for term in self.terms:
            ph = _lev_ratio(span_key, term.key)
            lex = _lev_ratio(span_norm.replace(" ", ""), term.norm.replace(" ", ""))
            via = "phonetic" if ph >= lex else "lexical"
            score = max(ph, lex)
            if best is None or score > best.score:
                best = Match(term=term.surface, score=score, via=via)
        return best
