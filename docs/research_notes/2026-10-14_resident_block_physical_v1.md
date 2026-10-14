# Resident recurrent block ROM: physical run v1 (2026-10-14)

Owner-approved physical run (owner 2026-10-14). Scope: Sol's build-only ROM from `2026-10-14_sol_resident_block_rom_and_int3_pack_v1.md`, executed once under the SC64 lock via the note's recipe.

## Identity and evidence
- ROM SHA-256 (verified before upload): `8f99aeff836624c3a080c171fa98cb9d667702f7b82a74ae09bcc287556dce4c`; ELF `c90d9fb7c3b1d572a4f71edc500caf3ffe3b1ea200db626cbec425967e950cac`; build id `t64rom1:rb1766b8e2e2458cd81790a`.
- PWD: **not applicable, no rebuild.** The ROM uses synthetic RDRAM-resident weights (`pi_weight_bytes=0`); no PI weight transfer occurs, so PI PWD=5 would change nothing in this measurement.
- SRAM capture SHA-256: `41a87e5ce96006a723b517b83733fd13139ce3573430d8deea12b04c370f56d7`.
- Evidence dir (private): `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/resident_block_ROM_20261014_v1/` (`capture/telemetry.sav`, `upload.log`, `capture.log`, `verify.log`, `resident_strict.json`).
- Generic extractor rejected the schema (expected); strict sibling verifier `verify_resident_block_physical_sram_v1.py` returned `accepted_strict_local_schema`, 63 stage rows.
- Caveats: ticks are raw CP0 Count at nominal 46,875,000/s (no count-calibrate run this session), so ms are nominal-clock. Dense INT3 prototype was not executed. Capture file tail has stale text after the payload (`T64HW,TRUNCATED`); verifier payload CRC passed.

## MEASURED-PHYS
- Correctness: block 512/512 outputs bit-exact (CRC 0a8fe7ae both), head 8192/8192 bit-exact (CRC 8136be40 both), guards passed, STATUS passed.
- Block (4 passes, independent KV): 30,774,443 ticks = 656.5 ms. Head (512-128-8192): 2,905,663 ticks = 62.0 ms.
- Per-stage totals over 4 passes (ticks / ms): rms_attn 42,362 / 0.90; q 2,646,834 / 56.5 (note: q is 8 heads, o and q similar); k 757,133 / 16.2; v 749,510 / 16.0; rope 38,823 / 0.83; kv_store 81,350 / 1.74; attention (CPU softmax) 7,274,383 / 155.2; o 2,630,124 / 56.1; residual_attn 22,260 / 0.48; rms_ffn 40,812 / 0.87; gate 5,146,006 / 109.8; up 5,243,058 / 111.9; swiglu 721,219 / 15.4; down 5,218,465 / 111.3; residual_ffn 32,793 / 0.70. Head: rms 11,432 / 0.24; rank 187,563 / 4.0; vocab 2,697,765 / 57.6.
- Linear substages (28 calls, 8,912,896 MACs): quant 871,070 (18.6 ms); cache 23,525 (0.5 ms); RSP 3,227,573 (68.9 ms); scale epilogue 18,258,658 (389.5 ms, 59% of block). CPU scale application, not the RSP, is the bottleneck.
- Effective MMAC/s: linear 8.91 M MAC / 0.6565 s = 13.6; incl. 0.52 M attention MAC 14.4; head 18.0.
- RDRAM: accounted high-water 2,557,264 B (2.56 MB); heap total 8,118,616 B, peak used 2,287,272 B, min free 5,831,344 B (5.83 MB). Excludes stack.

## ANALYTIC (3 physical layers, resident, no weight streaming, head once)
Per pass 164.1 ms (656.5/4); layer-pass costs assumed identical.
| passes | core ms | + head 62.0 | tok/s |
|---|---|---|---|
| 4 | 1969.6 | 2031.6 ms | 0.49 |
| 6 | 2954.3 | 3016.3 ms | 0.33 |
| 8 | 3939.1 | 4001.1 ms | 0.25 |
Far below the 1-2 tok/s target; the FP32 scale epilogue (59%) and CPU attention (24%) dominate and are the first optimization targets.
