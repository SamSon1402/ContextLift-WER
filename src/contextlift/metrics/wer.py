"""Word- and character-error-rate with explicit edit-distance alignment.

We compute a full Levenshtein alignment (not just the distance) so that callers
can inspect substitutions / deletions / insertions per utterance — which is what
you actually need when debugging *why* a domain term was missed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..text.normalize import NormConfig, normalize, tokenize


@dataclass
class ErrorCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_len: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.ref_len == 0:
            return 0.0 if self.errors == 0 else 1.0
        return self.errors / self.ref_len

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.ref_len + other.ref_len,
        )


@dataclass
class AlignmentResult:
    counts: ErrorCounts
    ops: list[tuple[str, str, str]] = field(default_factory=list)  # (op, ref, hyp)


def _levenshtein_align(ref: list[str], hyp: list[str]) -> AlignmentResult:
    n, m = len(ref), len(hyp)
    # dp[i][j] = edit distance between ref[:i] and hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                bt[i][j] = "="
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dele, ins)
                dp[i][j] = best
                bt[i][j] = "S" if best == sub else ("D" if best == dele else "I")

    ops: list[tuple[str, str, str]] = []
    counts = ErrorCounts(ref_len=n)
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j] if (i > 0 or j > 0) else "="
        if op == "=":
            ops.append(("=", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif op == "S":
            ops.append(("S", ref[i - 1], hyp[j - 1]))
            counts.substitutions += 1
            i, j = i - 1, j - 1
        elif op == "D":
            ops.append(("D", ref[i - 1], "*"))
            counts.deletions += 1
            i -= 1
        else:  # "I"
            ops.append(("I", "*", hyp[j - 1]))
            counts.insertions += 1
            j -= 1
    ops.reverse()
    return AlignmentResult(counts=counts, ops=ops)


def word_errors(reference: str, hypothesis: str, cfg: NormConfig | None = None) -> AlignmentResult:
    return _levenshtein_align(tokenize(reference, cfg), tokenize(hypothesis, cfg))


def char_errors(reference: str, hypothesis: str, cfg: NormConfig | None = None) -> ErrorCounts:
    ref = list(normalize(reference, cfg).replace(" ", ""))
    hyp = list(normalize(hypothesis, cfg).replace(" ", ""))
    return _levenshtein_align(ref, hyp).counts


def wer(reference: str, hypothesis: str, cfg: NormConfig | None = None) -> float:
    return word_errors(reference, hypothesis, cfg).counts.rate


def cer(reference: str, hypothesis: str, cfg: NormConfig | None = None) -> float:
    return char_errors(reference, hypothesis, cfg).rate
