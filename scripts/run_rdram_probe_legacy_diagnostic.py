#!/usr/bin/env python3
"""Explicitly scoped runner for out-of-slice legacy diagnostics, not Tick evidence."""

from __future__ import annotations

import argparse
import sys

import run_rdram_probe_physical as physical_runner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope", choices=("legacy-diagnostic",), required=True,
        help="confirm this capture is a legacy diagnostic, never preregistered Tick evidence",
    )
    scope, forwarded = parser.parse_known_args()
    sys.argv = [sys.argv[0], *forwarded]
    return physical_runner.legacy_diagnostic_main(scope=scope.scope)


if __name__ == "__main__":
    raise SystemExit(main())
