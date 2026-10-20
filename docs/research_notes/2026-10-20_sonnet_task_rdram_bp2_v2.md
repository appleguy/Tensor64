# Sonnet task: RDRAM B-P2 v2 geometry probe (Pak die map, VI-blank test, start delay) (2026-10-20 01:4x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Build + host tests only: no console, cart, USB, serial or SD access;
do not run `scripts/run_*` or `scripts/sc64_*` (I run the console under the SC64 lock). Owner question this serves (23:5x 10-19,
verbatim): "Do we think we know how to get the best performance out of RDRAM? Physical geometry of the memories and access
patterns, how the expansion pak behaves, tuning timing (possibly even differently for onboard vs expansion pak!)".

Read first: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` (s1 results and open questions),
`docs/research_notes/2026-10-20_rdram_probes_build_receipt_v1.md`, `benchmarks/n64/rdram_geometry_probe/` (main.c, gen_cases.py,
verify_capture.py + test, Makefile), `scripts/build_rdram_geometry_probe_v1.py`, the B-P1 capture
`/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261020-0124-bp1v2/usb_log.txt` (read only), libdragon
`/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7/boot/rdram.c` (`rdram_init`: chips get
ids 0, 2, 4, 6, one per 2 MiB; "4 MiB chips are actually two different 2 MiB chips in the same package").

## Facts from the physical captures (do not re-derive)
- B-P1 at the libdragon chip stride (chip_id << 10) found responders at chips 0, 2, 4, 6. DEVICE_ID decodes to 0, 2, 4, **4**
  (chip 6 reads back id 4), but chip 6's REF_ROW differs (swapped 0x818 vs 0x18 on 0/2/4), RI_REFRESH multibank = 0xF (IPL3
  configured 4 chips) and `get_memory_size()` = 8 MiB. So the s1 device map that deduplicated by decoded id (3 devices, ERROR
  device_count_mismatch, no ROW probe for 6-8 MiB) was wrong.
- s1 lost START/META/ADDR because the host USB reader attaches ~0.5 s after `upload --reboot`.
- s1 numbers: d0 bank 0 (0x000000-0x0FFFFF) is 3-6% slower than every other bank; hypothesis: VI scanning a framebuffer.

## Changes (keep every existing case name and parameter identical so s1 and s2 compare directly)
1. Start delay: `wait_ms(3000)` right after the debug init calls, before the first line (same as B-P1 commit f2068e7).
2. Device map = 2 MiB slices: slice d covers [2d, 2d+2) MiB and uses chip index 2d (libdragon assignment); expected slices =
   `get_memory_size()` / 2 MiB. A slice is present if chip 2d's DEVICE_TYPE matches the existing type check. Print every
   present chip (0..63) as now, plus `ROWREG,map,slices=..,expected=..,ids=<decoded id per slice, '/'-joined>`. ERROR only when a
   slice's chip does not respond. A repeated decoded id is informational, not an error.
3. ROW register probe for slices 1, 2 and 3 (chip 2d), same k = 3..20 + plain-A sequence as now.
4. Pak alias check (new ROWREG lines, tag `alias`): for (touch slice, read chip) in {(2,4), (2,6), (3,4), (3,6)}: uncached read of
   X = slice base + 0x100000 + (r << 11) for two distinct rows r in {5, 300}, then read ROW (reg 128) of the read chip; print
   touch slice, read chip, X, row_raw, row_sw. Purpose: does chip 6's ROW register follow accesses at 6-8 MiB (separate die) or at
   4-6 MiB (aliased)?
5. META adds: VI_CONTROL (0xA4400000), VI_ORIGIN (0xA4400004), VI_WIDTH (0xA4400008), two VI_V_CURRENT (0xA4400010) reads ~1 ms
   apart (moving = VI running), MI_VERSION, `get_memory_size()`. Schema string `t64_rdram_geometry_v2`.
6. New cases (generator, inside the shuffled list): `unc_seq_w0_b1` (uncached lw walk at 0x180000, d0 bank 1, same params as
   `unc_seq_w0`); `unc_pair_x_d2d3_b0` (0x480000 / 0x680000) and `unc_pair_x_d2d3_b1` (0x500000 / 0x700000), PAIR kind, ovh_pair.
7. VI-blank phase (after all shuffled cases, NOT shuffled): print `T64RDGEO,VIBLANK,before=<VI_CONTROL>,...`, write VI_CONTROL = 0
   (type blank; the same register write libdragon's display close does; no other VI writes), wait 50 ms, print the after value
   and two V_CURRENT reads, then run copies of: ovh_walk_lw, ovh_pair, unc_seq_w0, unc_seq_w0_b1, unc_seq_w1, unc_pair_s1M_d0,
   unc_pair_s512K_d0, cached_fill_64k_0, cached_fill_64k_1, spdma_1k_d0, spdma_1k_d1, each named `<name>_viblank`, overheads from
   the `_viblank` baselines. Also emit them in case_list.json with a `phase: "viblank"` field.
8. Verifier (`verify_capture.py` + tests): accept v2 schema; strict header checks (START/META/ADDR/ORDER present and in order),
   new line kinds, per-case math unchanged, CRC over the same line set definition as v1 extended to the new lines; summary JSON
   adds the slice map, alias lines and VI fields. Keep v1 logs verifiable (s1 regression: the 20261020-0114-bp2 capture should
   still fail strict only on the missing header lines).
9. Safety unchanged: `t64_crash_recovery_install()` first line of `main()`; reads may touch any RDRAM; writes only into W_d,
   PI_d and the single VI_CONTROL write; MI upper mode exactly like libdragon (odd registers only); interrupts disabled only
   around timed loops and register-read pairs.

## Deliverables
- Rebuild with `scripts/build_rdram_geometry_probe_v1.py` (or a v2 copy) into
  `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_bp2_v2/`; ROM sha256 via `zhash`; case count.
- Host tests pass (`python3 benchmarks/n64/rdram_geometry_probe/test_verify_capture.py`, plus a synthetic v2 log fixture).
- Receipt `docs/research_notes/2026-10-20_rdram_bp2_v2_build_receipt.md`: hash, case list delta vs v1, exact HIL command for me
  (runner `scripts/run_rdram_probe_physical.py`, same flags as s1), deviations.
- Commit only your files with `git commit -m "..." -- <paths>` (shared checkout: other agents have unrelated dirty files; never
  `git add -A`, never commit files you did not write). Push to main is fine.
- Final summary starts with "Needs you: nothing" or the blocker; list commits, ROM sha256, case count.
