"""Command-line interface for ContextLift-WER.

    python -m contextlift.cli eval   --config configs/medical_fr.yaml
    python -m contextlift.cli bench  --config configs/medical_fr.yaml
    python -m contextlift.cli adapt  --config configs/medical_fr.yaml --text "..."
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .bias.corrector import ContextualCorrector
from .bias.glossary import Glossary
from .config import ExperimentConfig
from .eval import run_eval, write_report

# --- tiny ANSI helpers (no dependency) ---
def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if sys.stdout.isatty() else s


BOLD = lambda s: _c("1", s)
DIM = lambda s: _c("2", s)
GREEN = lambda s: _c("32", s)
CYAN = lambda s: _c("36", s)
RED = lambda s: _c("31", s)


def _cmd_eval(args) -> int:
    cfg = ExperimentConfig.load(args.config)
    res = run_eval(cfg)
    print()
    print(BOLD(f"  {res.name}  ") + DIM(f"· {res.domain} · {res.n_utts} utterances · seed {cfg.seed}"))
    print(DIM("  " + "-" * 56))
    print(f"  {'WER  generic':<22}{RED(f'{res.wer_generic:>6.2f}%')}")
    print(f"  {'WER  adapted':<22}{GREEN(f'{res.wer_adapted:>6.2f}%')}")
    print(f"  {'CER  generic':<22}{RED(f'{res.cer_generic:>6.2f}%')}")
    print(f"  {'CER  adapted':<22}{GREEN(f'{res.cer_adapted:>6.2f}%')}")
    print(DIM("  " + "-" * 56))
    print(f"  {'absolute WER ↓':<22}{CYAN(f'{res.abs_wer_reduction:>6.2f} pts')}")
    print(f"  {'relative WER ↓':<22}{CYAN(f'{res.rel_wer_reduction:>6.1f}%')}")
    print(f"  {'jargon terms recovered':<22}{CYAN(f'{res.jargon_recovered:>6d}')}")
    print(DIM(f"  git {res.env['git_sha']} · python {res.env['python']} · {res.elapsed_s}s"))
    if args.show_rows:
        print(DIM("\n  per-utterance:"))
        for r in res.rows:
            tag = GREEN("✓") if r.wer_adapted <= r.wer_generic else RED("✗")
            print(f"   {tag} {r.id}  {r.wer_generic:5.1f}% → {r.wer_adapted:5.1f}%")
            if r.rewrites:
                for rw in r.rewrites:
                    print(DIM(f"       · {rw['span']!r} → {rw['replacement']!r} "
                              f"({rw['via']} {rw['score']:.2f})"))
    out = write_report(res, args.out)
    print(DIM(f"\n  report → {out}\n"))
    return 0


def _cmd_bench(args) -> int:
    """Run every config in configs/ and print a leaderboard."""
    cfg_dir = Path(args.config_dir)
    configs = sorted(cfg_dir.glob("*.yaml"))
    if not configs:
        print(RED(f"no configs found in {cfg_dir}"))
        return 1
    print()
    print(BOLD(f"  {'domain':<16}{'WER gen':>9}{'WER adp':>9}{'Δ abs':>8}{'Δ rel':>8}"))
    print(DIM("  " + "-" * 50))
    tot_g = tot_a = 0.0
    for c in configs:
        res = run_eval(ExperimentConfig.load(c))
        tot_g += res.wer_generic
        tot_a += res.wer_adapted
        print(f"  {res.domain:<16}{RED(f'{res.wer_generic:>8.2f}%')}"
              f"{GREEN(f'{res.wer_adapted:>8.2f}%')}"
              f"{CYAN(f'{res.abs_wer_reduction:>7.2f}')}"
              f"{CYAN(f'{res.rel_wer_reduction:>7.1f}%')}")
    n = len(configs)
    print(DIM("  " + "-" * 50))
    print(BOLD(f"  {'mean':<16}{tot_g/n:>8.2f}%{tot_a/n:>8.2f}%"
               f"{(tot_g-tot_a)/n:>7.2f}{((tot_g-tot_a)/tot_g*100 if tot_g else 0):>7.1f}%"))
    print()
    return 0


def _cmd_adapt(args) -> int:
    cfg = ExperimentConfig.load(args.config)
    glossary = Glossary.from_file(cfg.glossary_path)
    corrector = ContextualCorrector(glossary, cfg.corrector)
    res = corrector.correct(args.text)
    print()
    print(DIM("  generic:  ") + args.text)
    print(GREEN("  adapted:  ") + res.text)
    for rw in res.rewrites:
        print(DIM(f"     · {rw.span!r} → {rw.replacement!r} ({rw.via} {rw.score:.2f})"))
    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="contextlift", description="Text-only contextual adaptation for ASR.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("eval", help="evaluate a single config")
    pe.add_argument("--config", required=True)
    pe.add_argument("--out", default="runs")
    pe.add_argument("--show-rows", action="store_true")
    pe.set_defaults(func=_cmd_eval)

    pb = sub.add_parser("bench", help="run all configs as a leaderboard")
    pb.add_argument("--config-dir", default="configs")
    pb.set_defaults(func=_cmd_bench)

    pa = sub.add_parser("adapt", help="apply contextual biasing to one hypothesis")
    pa.add_argument("--config", required=True)
    pa.add_argument("--text", required=True)
    pa.set_defaults(func=_cmd_adapt)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
