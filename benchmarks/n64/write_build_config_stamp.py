#!/usr/bin/env python3
"""Write a deterministic build-config stamp only when effective inputs change."""

from __future__ import annotations

import os
import sys
from pathlib import Path

KEYS = (
    "T64_BUILD_CONFIG_CFLAGS",
    "T64_BUILD_CONFIG_ROM_TITLE",
    "T64_BUILD_CONFIG_PI_BLOB_BYTES",
    "T64_BUILD_CONFIG_MODEL_TRACE_FILE",
    "T64_BUILD_CONFIG_MODEL_WEIGHTS_FILE",
    "T64_BUILD_CONFIG_MODEL_TOKENIZER_FILE",
    "T64_BUILD_CONFIG_FALCON_EXTRA",
    "T64_BUILD_CONFIG_ROM_BUILD_ID",
)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: write_build_config_stamp.py OUTPUT")
    output = Path(sys.argv[1])
    content = "".join(f"{key}={os.environ.get(key, '')}\n" for key in KEYS)
    if output.exists() and output.read_text(encoding="utf-8") == content:
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
