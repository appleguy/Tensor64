# Task: x5v6 Engram 12x rows, 15 rows per SD sector (agy Flash; t64-codesign reviews)

**Why.** The trained CDB3 long-run Engram is 12x larger (rows [1179648, 1966080] per head, 4 heads x 2 orders, 34 B/row =
428 MB; `2026-10-21_cdb3_long_run_spec_v1.md:19-20`). The ROM's SD layout stores one 34 B row in a 128 B slot (4 rows per 512 B
sector, `x5v6_engram_real.h:7,15-17,45-49`), so the 12x table would need ~1.6 GB. Packing 15 rows per sector (15 x 34 = 510 <= 512)
needs 838,864 sectors = 429.5 MB and still costs 8 sector reads per token. ANALYTIC +~700M parameters at ~0 ms/token.
This task makes the ROM, host helper, builder and verifier speak that layout. No console, no SC64, no push.

**Where.** Leased worktree `/Volumes/NVM/AI_Agent_Runtime/worktrees/Tensor64-codesign-engram-rows12-20261022`, branch
`agent/codesign-engram-rows12` (created for you). Commit there with `git commit -- <paths>` (`git add` new files first); never
`git add -A`, never push. Reading the primary tree is fine; edit only in this worktree.

## Contract (compile-time, default OFF = byte-for-byte legacy behavior)
`-DX5V6_ENGRAM_ROWS12=1` (Makefile `X5V6_ENGRAM_ROWS12=1`, builder flag `--engram-rows12`, needs `--engram real`):
- `X5R_ROWS_O2 = 1179648`, `X5R_ROWS_O3 = 1966080` (hash modulus; the formula in `x5r_hash_o2/o3` is unchanged).
- `X5R_PER_SECTOR = 15`, `X5R_ENTRY_STRIDE = 34`; `x5r_lba`: `start_j + idx / 15`, `*entry = idx % 15`, sector counts
  `ceil(rows/15)` (78,644 per order-2 table, 131,072 per order-3 table), `X5R_BASE_LBA` stays 8192, so
  `X5R_LAST_LBA = 8192 + 4*78644 + 4*131072 - 1 = 847055`. The `X5R_LAST_LBA` enum already exists; keep it derived.
- Default OFF: `X5R_PER_SECTOR = 4`, `X5R_ENTRY_STRIDE = 128`, rows 98317 / 163841 exactly as today.
- Entry addressing: every use of `sd_buf[r] + sd_ent[r] * X5E_ENTRY_BYTES` in `x5v6_main.c` (lines ~1061, 1072, 1699; grep for
  others, including `x5v6_sd_bram_sched.h` and `x5v6_sd_stage_gate.h`) becomes `* X5R_ENTRY_STRIDE`. The decoder
  `x5r_decode_row` already reads only bytes 0..33 of the pointer it gets, so unaligned entries need no other change.
  In OFF builds the constant is 128, so generated code is unchanged: keep line counts of `x5v6_main.c` identical (edit in place,
  put new `#if` blocks only in the header). The builder's OFF path must keep ROM `.text` byte-identical: build g5l2 real
  `--text-pad 8192` before and after on the same commit base and compare `.text` sha256 (`objdump -s -j .text` or
  `mips64-elf-objcopy`); report both hashes.
- Anything else that asserts "entry < 4", "128", or the legacy sector counts (builder `engram` manifest block, runner,
  `experiments/t64_quality/verify_heldout_x5_v6.py` SD-section checks, `codesign/tools/extract_sd_check_points_v1.py`) must take
  the geometry from the manifest (`engram_layout`: rows per table, per_sector, stride, last_lba, sectors_needed) instead of
  hard-coded numbers. ROWS12 builds record the geometry; OFF builds record today's values.
- The card is opaque: nothing writes a 429 MB image. The strict verifier checks each logged `lba` is in [8192, last_lba] and
  `entry` < per_sector.

## Tests (host only; extend `experiments/t64_quality/test_heldout_x5_v6_engram_real.py` + `test_x5v6_engram_real.c`)
1. `hash` helper compiled with and without `-DX5V6_ENGRAM_ROWS12=1`. OFF outputs identical to a golden list taken from the
   unmodified code (generate it first from the base commit and pin 32 lines).
2. ROWS12: pin 16 `(j p2 p1 cur) -> idx lba entry` lines from a straight Python re-implementation (write the Python from the
   contract above, independent of the C).
3. ROWS12 mapping is a bijection and in range: for each table j, idx 0..rows-1 maps to unique `(lba, entry)` pairs, tables are
   contiguous and non-overlapping (last row of table 7 lands at `lba == X5R_LAST_LBA`, entry `1966079 % 15`), `lba <= LAST_LBA`.
4. Decode of a row at stride 34 inside a synthetic 512 B sector equals decode of the same bytes at stride 128 (all 15 slots).
5. Verifier: synthetic good log with ROWS12 geometry PASSes; a log with entry 15 or lba 847056 FAILs; OFF log with entry 4 FAILs.
6. Existing tests still pass.

## Finish line (report this)
- `python3 -m pytest -q experiments/t64_quality/test_heldout_x5_v6_engram_real.py experiments/t64_quality/test_heldout_x5_v6.py`
  (anaconda python3, repo root, no `-I`) passes; list counts.
- Builds with `N64_INST=/Users/tech/.local/share/n64-toolchain`: g5l2 real `--text-pad 8192 --pi-fast` OFF (report `.text` sha,
  must equal base) and with `--engram-rows12` (report ROM sha256, manifest `engram_layout`, RDRAM estimate, I-cache alias guard
  result; if the guard FAILs, report it, do not paper over it). Output roots under
  `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_rows12/` (new dirs only).
- Commits listed. Stop and report on anything that would need a guess about hardware behavior.
