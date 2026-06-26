"""A lightweight French phonetic key (dependency-free).

ASR errors on domain terms are overwhelmingly *acoustic*: the model hears the
right sounds but emits the wrong graphemes, often splitting one token into
several ("amoxicilline" -> "amoxi siline", "EBITDA" -> "e bit da"). Comparing a
phonetic key instead of the surface form lets us recognize that two very
different spellings would have *sounded* the same, which is exactly the signal
contextual biasing needs.

This is a pragmatic French-tuned key in the spirit of Soundex / Phonex, not a
full grapheme-to-phoneme model. It is intentionally small, deterministic and
unit-tested. A production system would swap in a trained G2P (e.g. via NeMo),
which is why `phonetic_key` is the single seam the rest of the package depends
on.
"""
from __future__ import annotations

import re

from ..text.normalize import strip_accents

_NASAL = [
    ("ain", "1"), ("ein", "1"), ("in", "1"), ("im", "1"), ("yn", "1"),
    ("aim", "1"), ("un", "1"),
    ("an", "2"), ("am", "2"), ("en", "2"), ("em", "2"),
    ("on", "3"), ("om", "3"),
]

# Ordered digraph / vowel-cluster rewrites (applied before single-letter rules).
_DIGRAPHS = [
    ("eau", "o"), ("au", "o"),
    ("ph", "f"), ("th", "t"),
    ("qu", "k"), ("gu", "g"),
    ("ch", "5"),   # /ʃ/
    ("sch", "5"),
    ("gn", "n"),
    ("ill", "y"), ("ail", "ay"), ("eil", "ey"),
    ("ai", "e"), ("ei", "e"), ("ay", "e"),
    ("ou", "u"), ("oi", "wa"),
    ("ce", "se"), ("ci", "si"), ("cy", "si"),
    ("ge", "je"), ("gi", "ji"), ("gy", "ji"),
    ("ss", "s"),
    ("x", "ks"), ("w", "v"),
]

_DEDUP_RE = re.compile(r"(.)\1+")
_VOWEL_RUN_RE = re.compile(r"[aeiouy]{2,}")


def phonetic_key(word: str) -> str:
    """Return a compact phonetic key for a single French word."""
    w = strip_accents(word.lower())
    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return ""

    for src, dst in _NASAL:
        w = w.replace(src, dst)
    for src, dst in _DIGRAPHS:
        w = w.replace(src, dst)

    # remaining single-letter rules
    w = w.replace("c", "k").replace("ç", "s").replace("q", "k")
    w = w.replace("h", "")  # h is silent in French

    # collapse repeated chars and long vowel runs
    w = _DEDUP_RE.sub(r"\1", w)
    w = _VOWEL_RUN_RE.sub(lambda m: m.group(0)[0], w)

    # drop a single trailing silent vowel 'e' (porte ~ port)
    if len(w) > 2 and w.endswith("e"):
        w = w[:-1]
    # drop a trailing silent consonant (French finals d/t/s/x/z/p/g are usually mute)
    if len(w) > 2 and w[-1] in "dtsxzpg":
        w = w[:-1]
    return w


def phrase_key(phrase: str) -> str:
    """Phonetic key for a multi-word phrase, ignoring word boundaries.

    Word boundaries are dropped on purpose: the whole point is that
    "amoxi siline" and "amoxicilline" must collapse to the same key.
    """
    return "".join(phonetic_key(tok) for tok in phrase.split())
