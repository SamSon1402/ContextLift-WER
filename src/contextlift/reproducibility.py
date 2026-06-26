"""Reproducibility helpers: pin the seed, capture the environment.

A WER number is only meaningful if you can reproduce it. Every eval run records
the seed, Python/platform versions, package versions and git SHA into its report
so any row on a leaderboard can be traced back to exact conditions.
"""
from __future__ import annotations

import platform
import random
import subprocess
import sys
from importlib import metadata


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "nogit"


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except Exception:
        return "absent"


def capture_env(seed: int) -> dict:
    return {
        "seed": seed,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": _git_sha(),
        "packages": {name: _pkg_version(name) for name in ("pyyaml", "numpy", "torch", "faster-whisper")},
    }
