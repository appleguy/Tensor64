# mamba2_scan_precision_v1

HOST numerical oracle (numpy int64 emulation, CPU only, no model/GPU/console) for the int16 Mamba2 scan arithmetic of
`benchmarks/n64/rsp/rsp_mamba_scan.S`. Parameters come from the generic Mamba2 initialisation prior, not a trained checkpoint.
Python is used because the question is numerical emulation; nothing here is fleet or ops code.

- `scan_precision.py` - oracle (`--out`, `--seeds`, default 24). `test_scan_precision.py` - 2 tests (`python3 -m pytest -q`).
- `scan_precision_result_v1.json` - committed result (script SHA-256 inside), `run_stdout.txt` - its console table.
- Design note and reading: `docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md`.
