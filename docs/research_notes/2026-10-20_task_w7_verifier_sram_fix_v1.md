# Task: W7 runner/verifier reads SRAM telemetry + per-case ms/token reducer (2026-10-20 11:0x PDT)

From `t64-codesign` (review of the W7 build, receipt `docs/research_notes/2026-10-20_w7_overlap_build_receipt_v1.md`).
Host-side Python only. Do NOT touch any C source, the builder, the ROMs or the build directories (ROM hashes must stay
f0a2ef5e... and 34152a9e...). No console, cart, USB, serial or SD: never execute `scripts/run_*` or `scripts/sc64_*`
(reading them is fine). Do not read `docs/research_notes/w6_round_20261020/`.

## Defect 1 (blocking): the runner validates the wrong log
`scripts/run_w7_overlap_v1_physical.py` calls `validate_capture(meta, usb_log)` on `guest_usb.log`. But the ROMs write every
`T64BENCH,...` record through `w7_log()` -> `t64_hwtelemetry_logf()`, which stores it in the SRAM telemetry payload and mirrors
only lines starting with `ERROR,` or `STATUS,` to USB (`benchmarks/n64/hardware_telemetry.c:354-358`). So E2E_TOK, W7_CASE,
X5_CASE_IO and W7_P4_WIN never reach `guest_usb.log`, and every real run would fail the verifier. X5 v3 verifies the captured
SRAM instead: `experiments/t64_quality/verify_heldout_x5_pingpong_capture_v3.py` uses
`scripts.verify_grouped_stream_physical.read_crc_checked_payload(image) -> (text, sram_meta)` on `capture/telemetry.sav`.
Fix:
- Runner: after `live.capture(...)` succeeds, decode `out / "capture/telemetry.sav"` with `read_crc_checked_payload` and run
  `validate_capture(meta, text)` (and `p4_summary` for ROM B) on that text. Keep `guest_usb.log` as-is (it still drives
  fast-fail on ERROR/STATUS/CRASH while the ROM runs). Write the decoded text to `out / "telemetry.txt"`; put `sram_meta`
  and the new per-case summary (below) into `strict.json`. Keep `telemetry_sha256` in the receipt.
- Verifier CLI: replace `--log` with `--sram PATH` (telemetry.sav, decoded the same way); keep a `--text PATH` option for
  already-decoded text so the tests and later re-verification can use either.

## Defect 2 (needed for scoring): no ms/token output
The scored metric is the decoded token's ms/token per case, median over 3 sessions per ROM. Add to the verifier:
- `case_summary(text) -> dict[case -> {...}]` from the rep 0 rows: `ms_per_decoded_token = ticks * 1000 / ticks_per_sec`
  (`E2E_TOK` `ticks`; `ticks_per_sec` from that case's `W7_CASE` row for ROM A or `X5_CASE_IO` row for ROM B), plus
  `compute_ticks`; ROM A decode-scope `W7_CASE` fields (wait_* ticks, cache_ticks, cpu_rows_ticks, rsp_waits, commands)
  converted to ms; ROM B `X5_CASE_IO` fields (pi_wait_ticks, pi_window_ticks, post_fence_cache_ticks, map_ticks in ms;
  isr_issued, poll_issued, isr_completed, poll_completed, isr_stale); `delta_ms_vs_control` against `ctrl_resident` (A) or
  `x5g3_ring_cr` (B).
- `--aggregate DIR [DIR ...]` mode: read each capture directory's `strict.json` (or decode its `capture/telemetry.sav`), require
  every capture to have passed, and print per case the per-session ms/token list, the median, min-max spread, and the
  median delta vs the control; for ROM B also the per-session and median P4 `median_percent_of_alone` values. Output JSON to
  stdout and to `--output` if given. Label it `"evidence": "MEASURED-PHYS"` only when all inputs passed; otherwise refuse.

## Tests (extend `experiments/t64_quality/test_w7_overlap_v1.py`)
- Build a synthetic T64HW02 SRAM image whose payload is the existing `good_log_a()` / `good_log_b()` text (use the envelope
  constants in `scripts/verify_grouped_stream_physical.py`; CRC32 over the payload; DONE marker; hz 46,875,000) and check
  that `--sram` verification passes, that a USB-only text (only `STATUS,`/`ERROR,` lines) fails, and that a flipped payload
  byte fails the CRC.
- `case_summary` gives the right ms/token for a known `ticks`/`ticks_per_sec`, and delta vs control.
- `--aggregate` over three synthetic passed captures gives the right medians; one failed capture makes it refuse.
- Keep all existing tests passing: `.venv/bin/pytest -q experiments/t64_quality/test_w7_overlap_v1.py`.

## Deliverables
- Commits (explicit pathspecs, never `git add -A`; shared checkout and index; `bash scripts/check_upstream_main_only.sh` first;
  push to main): runner, verifier, tests.
- Append a section "Addendum 2026-10-20: SRAM verification fix" to the build receipt: the defect, the fix commit, test output
  line, and the updated exact HIL commands plus the aggregate command
  (`python3 experiments/t64_quality/verify_w7_overlap_v1.py --aggregate .../captures/<s1> <s2> <s3> --output ...`).
  State that ROMs and build dirs are unchanged (re-check both ROM zhash values against the receipt table).
- Return: commit shas, pytest output line, the two zhash values.

Stop only on a concrete blocker you cannot fix inside these rules; then return the exact failing command and its output.
