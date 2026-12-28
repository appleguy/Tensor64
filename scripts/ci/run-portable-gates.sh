#!/bin/bash
set -euo pipefail
python3 scripts/test_hardware_telemetry_extractor.py
python3 scripts/test_sc64_capture_artifacts.py
python3 scripts/test_sc64_live_policy.py
# Exercise schedule discovery, including the ordinary reader and public CLI.
python3 -B -m unittest \
  codesign.event_sim.test_buffer_search \
  codesign.event_sim.test_buffer_replay \
  codesign.event_sim.test_buffer_oracle \
  codesign.event_sim.test_buffer_challenge \
  codesign.event_sim.test_buffer_stream \
  codesign.event_sim.test_reader_challenge \
  codesign.event_sim.test_v6_attribution \
  codesign.event_sim.test_v6_token_search \
  codesign.event_sim.test_v6_first_readout_trace \
  codesign.event_sim.test_t1_forecast_pages \
  codesign.event_sim.test_cart_regions \
  codesign.event_sim.test_v8_native_search \
  codesign.event_sim.test_v8_native_buffers \
  codesign.event_sim.test_v8_native_rdram \
  codesign.event_sim.test_v8_native_width_overlap \
  codesign.event_sim.test_public_tick.PublicCLITest
python3 -B -m py_compile \
  scripts/sc64_capture.py \
  scripts/sc64_live.py \
  scripts/sc64_physical_harness.py \
  benchmarks/n64/extract_hardware_telemetry.py
