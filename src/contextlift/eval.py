"""Evaluation harness.

Loads an eval set, runs the pipeline with biasing OFF (generic baseline) and ON
(contextual adaptation), and reports the WER/CER gap — the single number that
proves the adaptation is worth anything.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .asr.whisper_backend import ReplayBackend
from .bias.corrector import ContextualCorrector
from .bias.glossary import Glossary
from .config import ExperimentConfig
from .metrics.wer import ErrorCounts, cer, word_errors
from .pipeline import AdaptivePipeline
from .reproducibility import capture_env, set_seed


@dataclass
class UttRow:
    id: str
    reference: str
    generic: str
    adapted: str
    wer_generic: float
    wer_adapted: float
    rewrites: list[dict] = field(default_factory=list)


@dataclass
class EvalResult:
    name: str
    domain: str
    n_utts: int
    wer_generic: float
    wer_adapted: float
    cer_generic: float
    cer_adapted: float
    abs_wer_reduction: float
    rel_wer_reduction: float
    jargon_recovered: int
    rows: list[UttRow]
    env: dict
    elapsed_s: float

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("rows")
        return d


def _load_eval(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def run_eval(cfg: ExperimentConfig) -> EvalResult:
    set_seed(cfg.seed)
    t0 = time.perf_counter()

    glossary = Glossary.from_file(cfg.glossary_path)
    corrector = ContextualCorrector(glossary, cfg.corrector)
    data = _load_eval(cfg.eval_path)

    hyps = {r["id"]: r["generic_hypothesis"] for r in data}
    backend = ReplayBackend(hyps)
    pipeline = AdaptivePipeline(backend, corrector)

    gen_w = ErrorCounts()
    adp_w = ErrorCounts()
    gen_c = ErrorCounts()
    adp_c = ErrorCounts()
    recovered = 0
    rows: list[UttRow] = []

    for r in data:
        ref = r["reference"]
        out = pipeline.run(r["id"])
        wg = word_errors(ref, out.raw).counts
        wa = word_errors(ref, out.adapted).counts
        gen_w += wg
        adp_w += wa
        gen_c += cer_counts(ref, out.raw)
        adp_c += cer_counts(ref, out.adapted)
        recovered += len(out.correction.rewrites)
        rows.append(
            UttRow(
                id=r["id"],
                reference=ref,
                generic=out.raw,
                adapted=out.adapted,
                wer_generic=round(wg.rate * 100, 2),
                wer_adapted=round(wa.rate * 100, 2),
                rewrites=[vars(rw) for rw in out.correction.rewrites],
            )
        )

    wer_g = gen_w.rate * 100
    wer_a = adp_w.rate * 100
    rel = (wer_g - wer_a) / wer_g * 100 if wer_g > 0 else 0.0

    return EvalResult(
        name=cfg.name,
        domain=cfg.domain,
        n_utts=len(data),
        wer_generic=round(wer_g, 2),
        wer_adapted=round(wer_a, 2),
        cer_generic=round(gen_c.rate * 100, 2),
        cer_adapted=round(adp_c.rate * 100, 2),
        abs_wer_reduction=round(wer_g - wer_a, 2),
        rel_wer_reduction=round(rel, 1),
        jargon_recovered=recovered,
        rows=rows,
        env=capture_env(cfg.seed),
        elapsed_s=round(time.perf_counter() - t0, 4),
    )


def cer_counts(reference: str, hypothesis: str) -> ErrorCounts:
    from .metrics.wer import char_errors

    return char_errors(reference, hypothesis)


def write_report(result: EvalResult, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.name}.json"
    payload = asdict(result)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
