# Task: X5 v5 review fixes (ROM + verifier), then rebuild build_r2 (2026-10-20 22:4x PDT)

From `t64-codesign` (review of 2e5d129..b8278f5, spec `2026-10-20_task_heldout_x5_v5_sd_hold_steady_v1.md`). Build and host
tests only: no console, cart, USB, serial or SD; do not run `scripts/run_*` or `scripts/sc64_*`. Do not touch v4 files or
`codesign/tools/x5v5_phase_model_v2.py`.

## ROM `benchmarks/n64/heldout_x5_v5/x5v5_main.c`
1. **Steady gap.** `tok_crc[j] = e_crc32_be_floats(state.logits, E_VOCAB)` runs between back-to-back windows: a bitwise CRC
   over 32 KB (`kernels/utils.c:7-33`, ~1.6M cycles, ~17 ms ANALYTIC) while the PI keeps streaming, so steady windows read low.
   Instead memcpy `state.logits` into per-token buffers (allocate only in steady cases; tokens 0-2; token 3 uses `state.logits`)
   and CRC all after the loop. Between windows keep only the memcpy and array stores. Log `period_ticks` = t0[j+1]-t0[j]
   (j = 0..2) in the STEADY line (`period0_ms..period2_ms`, `gap_max_ms` = max(period - window)); target gap < 0.5 ms.
2. **Hold arming order** in `stream_token_end`: set `chain.sd_hold = 1` AFTER `if (sd_pending && !sd_service(true)) ...`
   (sd_service clears the hold) and before `chain_token_end()`.
3. **Per-token SD stats.** Keep per-timed-token arrays (job ticks, sd_pi_wait ticks, deadline hits, forced jobs, job reason,
   job start after token start) and log one `T64BENCH,X5_SD_TOK,case=,rep=,j=,...` line per token after the loop, in addition
   to the existing X5_SD line.
4. Restore the two dropped in-code comments (cpu_read_ranges once outside timing; clear a stale PI interrupt).

## Verifier `experiments/t64_quality/verify_heldout_x5_v5.py`
Start from v4's verifier as of 938fc74 and make only the v5 changes; v4 checks that were dropped must come back:
a. manifest schema; `STATUS,heldout_x5_v5,passed` and `X5V5_DONE,1` markers; `T64HW,TRUNCATED` -> fail.
b. cache tick fields (kernel / pre_dma / post_fence) present and >= 0; every manifest plan field compared, not only
   transfers / pi_bytes.
c. X5SEC USB sector parsing + host Engram oracle CRC == device `scratch_crc`, `cpu_ref_match=1`, `reread_match=1` on every SD
   case (same CLI args as v4).
d. `ticks_per_sec` must be present (CP0 Count = 46,875,000); fail if missing (the current default 93,750,000 is wrong).
e. Invariant 3: if a PI_ISSUE's previous slot occupant belongs to any timed step, require its last-pass PASS_END exists and
   precedes the issue (v4 behavior; the current code passes when it is missing). Keep 938fc74's READY-before-window rule.
f. Chrome JSON + CSV as v4 (stage names, cache kinds, RSP kinds, RSP-wait intervals, SLOT detail, layer-pass load/last_pass
   args, `displayTimeUnit`, CSV `detail` column, `main`/`isr` source names) plus the TOKEN windows; downstream tools read them.
g. strict.json per steady case: ms of the 4 tokens, `steady_ms`, 3 periods, `gap_max_ms`, per-token deadline_hits /
   sd_pi_wait_ms / SD job reason from X5_SD_TOK and from the trace (must agree; else fail). Non-steady cases as v4.
h. Tests (`test_heldout_x5_v5.py`): keep every v4 test, plus failing fixtures for: owner PASS_END missing at an issue,
   truncated telemetry, missing DONE, scratch CRC mismatch, ticks_per_sec missing, steady gap_max_ms present.

## Then
Rebuild both ROMs into `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r2/{f1024,f1344}`; update the receipt
(`2026-10-20_heldout_x5_v5_build_receipt_v1.md`: new sha256 via `zhash`, RDRAM per case incl. the logits buffers, build_r2 HIL
commands, test output, a "review fixes" section listing 1-4 and a-h with file:line). Git: `bash scripts/check_upstream_main_only.sh`
first; `git add` only your files; `git commit -m "..." -- <paths>`; never `git add -A`; push to main.
