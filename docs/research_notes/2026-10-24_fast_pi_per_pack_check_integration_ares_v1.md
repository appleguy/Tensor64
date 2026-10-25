# Per-pack weight check, production-path variant: Ares (EMULATOR) result, seven fault cells

Evidence class: EMULATOR (ares a776c509 + t64-rsp-profiler). Not a physical-console result; no PI timing is modelled, so these cells prove function (signatures match, faults are detected and recovered, tokens are unchanged), not cost.
Design and registered prediction (committed before any ROM or builder edit): `2026-10-24_fast_pi_per_pack_check_integration_design_v1.md` (129884ad).
Build: `scripts/build_heldout_x5_v6.py --builds g5l2 --engram real --pi-fast --text-pad 16384 --wcheck --emu [--wcheck-inject MODE:125:LAYER:MAT:5]` from committed sources of branch `agent/t64-codesign-wcheck-integration` (commit 59ca0288). Fault spec: model_pass_index 125 (the first timed token), word 5, layer:matrix per cell below.
Report: `benchmarks/n64/wcheck_v1/ares_cells_report.py` (fail-closed against the registered table; exit 0), raw JSON `2026-10-24_fast_pi_per_pack_check_integration_ares_v1.json`.

## Result: all seven registered cells match

| Cell | Injection (layer:matrix) | sig mismatch | cpu mismatch | re-reads | recovered | fail | injected | status | tokens vs production oracle |
|---|---|---|---|---|---|---|---|---|---|
| clean | none | 0 | 0 | 0 | 0 | 0 | 0 | passed | equal (4/4, hash 087b8c8b) |
| code | Wo code word (3:3) | 1 | 0 | 1 | 1 | 0 | 1 | passed | equal |
| scale | one scale word (2:0) | 0 | 1 | 1 | 1 | 0 | 1 | passed | equal |
| norm | attn_norm word (5:0) | 0 | 1 | 1 | 1 | 0 | 1 | passed | equal |
| embed | step-embed word (4:0) | 0 | 1 | 1 | 1 | 0 | 1 | passed | equal |
| late | Wd code word between loop 0 and 1 (6:6) | 1 | 0 | 1 | 1 | 0 | 1 | passed | equal |
| persist | Wo code word, flipped again after the re-read (3:3) | 1 | 0 | 1 | 0 | 1 | 2 | failed | run stops: first error `wcheck_unrecoverable_cmd idx=24 pass=125 try=2` |

- Tokens: the four timed tokens (id 4682 each; logits CRC32 8c238963, 121792b6, f65ceb80, e37b7bab) are identical to `expected.json`, which is the production ROM's (ac6fbcdd) host-oracle expectation, in the clean cell and in every recovered cell. The ROM also self-checks each token against that file (`STATUS passed`).
- Counts per clean case: 1,280 packs and 15,360 commands over the whole case (prefill + 4 timed tokens), zero mismatches, zero re-reads.
- Recovery restores the fast timing: `fast_sets=2` in every recovered cell (slow-timing set for the re-read, fast set back; the clean cell has 0). The console read-back of the PI registers after recovery is still to be taken on hardware.
- The persist cell stops through the stream: after the aborted command the pack ring deadlocks (`p5_deadlock`, `decode_mismatch id=-1`) and the case ends `failed`; the counters line is still written on that path (packs=1254, cmds=15035). That deadlock text is a consequence of abandoning the stream, not a second fault.
- Signature evidence: each cell with a signature mismatch carries `X5_WCHECK_SIG` lines (got = RSP lane sum, want = directory); the code cell differs from the directory in one 16-bit lane (`...aeb9` vs `...afb9`), as a one-bit code flip predicts.

## Sizes (assembled; the kernel is the SOL5 production Batch kernel plus the lane-sum signature)

| | production | check variant | limit |
|---|---|---|---|
| RSP ucode text (IMEM) | 3,664 B | 3,776 B | 4,096 B |
| RSP ucode data (DMEM) | 3,968 B | 4,032 B | 4,096 B |
| ROM (text pad 16,384 so the I-cache alias audits pass) | | +16,384 B (16,580,608 B) | |

Cartridge growth is 704 B per core file (directory header + 352 B per layer). The pad changes the position of `rsp_gemv` and `prepare` in the CPU image by a multiple of 16 KiB: layout uncertainty for the console delta (the earlier layout test measured a same-session layout effect of +0.67 ms/token for a different perturbation; this one is not yet measured).

## What went wrong first, and the fix (honest record)

The first Ares attempt failed in every cell, clean included, at the first command (`wcheck_unrecoverable_cmd idx=0`): the signature DMA landed all zeros. Cause: `rsp_lane_sum_probe/generate.py:overlay_variant` replaced the first textual occurrence of the `unpack_preloaded` macro body, and the identical body text also sits inside `unpack_4words` (used by the unused Run command), so the lane-sum variant went into Run and Batch kept the original macro. Fixed in dfe46167 by anchoring on the macro header. Consequences:
- The measured +64.06 +/- 0.04 clk/tile (2026-10-24_rsp_lane_sum_kernel_physical_v1.md) is unaffected: it came from the stopwatch arms, which build the macro from `macro_text` correctly and are byte-identical before and after the fix. Only `rsp_lsum_prodsig.S` (an IMEM-size build, never executed) changed, with the same size (3,744 B; ELF hash updated in `bytecheck.json`).
- The numbers in the integration design (IMEM bands) are unchanged because the instruction count is identical.
- Second finding: my own debug evidence lines used `X5_STEP_FAIL`, whose in-window latch keeps only the first error, so they hid the real failure record in the persist cell and printed ERROR lines in passing cells. They are now kept in memory and printed after the case as `X5_WCHECK_SIG`; the counters are also logged on the case failure path (ninth insert-only block).
- Ares needed `run_ares_rsp_profile.py --ram-wait`: EMU builds buffer the T64BENCH lines into the save RAM, which Ares writes only after the guest finishes, and the old 2 s settle terminated it first (blank RAM).

## What this does not show
- Cost: Ares has no PI/RSP timing; the registered +33.4 ms/token (HIT band +28.4..+38.4) is judged only on the console.
- Real PI errors: all faults are injected by software through the uncached alias; natural mismatch rate on the console was 0 in 78.9 MiB (2026-10-24_fast_pi_per_pack_check_console_v1.md).
- The WCHECK-off build was verified code-identical (.text/.data) to production at d5d0c1db; the later changes are inside the guarded blocks only (insert-only test passes with nine blocks).

Scratch (not committed): `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/wcheck_ares3/<cell>/` (ROM, ares log, save RAM, receipt).
