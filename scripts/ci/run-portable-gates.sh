#!/bin/bash
set -euo pipefail
python3 scripts/test_hardware_telemetry_extractor.py
python3 scripts/test_sc64_capture_artifacts.py
python3 scripts/test_sc64_live_policy.py
python3 -B -m py_compile \
  scripts/sc64_capture.py \
  scripts/sc64_live.py \
  scripts/sc64_physical_harness.py \
  benchmarks/n64/extract_hardware_telemetry.py
