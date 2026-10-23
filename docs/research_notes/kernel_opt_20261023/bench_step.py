#!/usr/bin/env python3
"""Thin entrypoint wrapper for experiments/t64_quality/bench_step.py."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.bench_step import main

if __name__ == "__main__":
    main()
