# Fast-PI per-pack weight check: design and bottom-up pricing v1 (t64-codesign, 2026-10-24 ~8:30 PM PDT)

Owner decision (selector 2026-10-24, "Per-pack CRC + re-read"): production ROMs verify a check per weight pack and re-read at the slow timing (5,5,15,1) on mismatch; fast PI (5,4,15,0) to production is the immediate priority (A44). This note prices the check options BEFORE any ROM exists. CPU only, nothing on the console. Script: `codesign/event_sim/weight_check_price_v1.py` (6 tests in `test_weight_check_price_v1.py`); run `python3 -m codesign.event_sim.weight_check_price_v1`. Labels: SOURCE (file), PHYS (console), SIM-PIPE (rsp_pipe), SIM-TICK (frozen Tick), HEUR (assumption). Every input and its locator is in `INPUTS` of the script.

## Result in four lines
1. A CRC on the CPU cannot be used: reading the pack at all costs 367.9 ms/token (PHYS line fill x 861,680 lines, G5L2), CRC32 slice-by-4 1,434 ms, byte table 1,885 ms, bitwise 6,692 ms. Even the cheapest sum-type CPU check costs 432-487 ms/token (52-58% of the 835.5 ms PHYS wall), against a fast-PI gain of 114.9 ms/token (SIM-TICK, paired error +0.3 ms vs PHYS).
2. The viable check is inside the RSP GEMV, which already reads every code byte: a lane-wise 16-bit sum of each `lqv`'d vector costs +64 clk/tile (SIM-PIPE, 827 -> 891 per 4-iteration tile block) = 27.2 ms/token at G5L2 (3.3% of wall). The scales (scalar `lhu` path) and the norms/step embeds (18,816 B/pack) get a CPU Fletcher-64: 5.9 ms/token. Total about 33.7 ms/token (4.0%), leaving about -79 ms/token net of the fast-PI gain (SIM, includes the 2.3 ms expected re-read at the error bound).
3. Re-read cost at the observed error bound: 2,816 MiB at fast timing with 0 errors (PHYS) bounds the error rate below 4.06e-9 per word (95%), i.e. at most 0.0140 errors/token at G5L2 (one per 71 tokens at the bound), 164 ms per record re-read in the worst case: 2.3 ms/token expected at the bound, 0 at the point estimate.
4. Honest limit: the "CRC" in the owner's selector is honoured as a policy (verify per pack, re-read slow), but the check value is a checksum, not a CRC32; detection strength is below.

## Hook points (x5v6, benchmarks/n64/heldout_x5_v6/x5v6_main.c unless stated)
| Role | Where | Use |
|---|---|---|
| Expected values | builder `scripts/build_heldout_x5_v6.py:213` (64-byte core header: magic 8 B, layers 4 B, reserved 4 B, entries from byte 16 at 8 B dense / 16 B MoE, so bytes 32-63 free in dense) and the guest parse `x5v6_main.c:380-409` | append a check directory at the image end, pointer in header byte 32; 128 B/record (7 matrices x 16 B signature + 8 B Fletcher-64), 1.25 KiB at G5; read once at load |
| Pack DMA issue | `issue_load` 518-533 (DMA at 531); chain path `chain_hw_start` 588-615 (DMA registers 609-611) | unchanged; the pack is the whole layer record |
| Pack completion | `fence_pending` 535-562 (invalidate of the CPU tail only at 559); `chain_cache_finalize` 636-644 (invalidate at 641); wait loop `x5v6_main.c:1177-1221`, `EV_FENCE_END` 1221, finalize 1222, `map_stream_layer` 1224 | CPU companion check goes after 1222, before 1224; needs a FULL-slot invalidate only for a CPU full-pack check (not the recommended route) |
| RSP signature compare | `rsp_gemv` 287-302 (`rspq_write` 292, `rspq_wait` 296); overlap path `x5v6_overlap.h:78-91` (issue, 192-row chunks, `X5O_CHUNK_ROWS` line 10) and wait `x5o_ffn_wait` ~98-106 | read the 16 B signature after the wait, add chunk signatures lane-wise mod 2^16 (additive), compare at matrix end; do not consume the output before the compare passes |
| Re-read protocol | `chain_pass_start` 680-698 (`chain.stopped = 1` at 698), `chain_resume` 706, `x5_pi_fast_set(bool)` 719-726 (mask IRQ, wait PI idle, write 4 registers, read back) | stop the chain, wait for the in-flight next DMA, `x5_pi_fast_set(false)`, re-issue the same pack into the same slot, verify, `x5_pi_fast_set(true)`, `chain_resume`; the ring slot stays held because it is freed only after the last loop |
| Pack unit | `LOADS_PER_STEP = G x 2` (49), `X5V6_R` loops per load | pack = one logical load = one layer record |

## Geometry (SOURCE, derived and asserted in the tests)
Record 1,378,688 B = codes 1,359,872 (1,328 tiles of 1,024 B) + scales 10,624 + norms/step embeds 8,192 (= `layer_cpu_off` tail); README gives 8,272,128 B/token over 6 loads = the same 1,378,688. 344,672 words, 86,168 16-byte lines. Packs per token: 6 at G3R2 (8.27 MB), 10 at G5L2 (13.79 MB); each pack is read by the RSP twice (R2) so the RSP signature runs on every pass (a pass-0-only variant needs a second kernel copy, which does not fit the 4,096 B IMEM next to the 3,664 B text). MoE keeps two DMAs per logical load (shared record + expert); the pack is then the shared record and the expert record separately.

## Pricing (G5L2, 10 packs/token; G3R2 in the script output)
| Option | ms/pack | ms/token | % of 835.5 ms wall | Inputs |
|---|---|---|---|---|
| CPU read, no compute (floor) | 36.8 | 367.9 | 44.0 | PHYS 427 ns/16 B line (`2026-10-20_rdram_physical_answers_v1.md:51`; 502 ns if every line opens a row) x SOURCE line count |
| A CRC32 bitwise (`x5e_crc32`, `x5v6_engram.h:78`) | 669.2 | 6,691 | 801 | 43 instr/B counted from the loop (SOURCE) + PHYS fill |
| B CRC32 byte table, 1 KiB | 188.5 | 1,885 | 226 | 8 instr + 2 bubbles per byte (HEUR bubbles), table-vs-stream conflict +12.5% fills (HEUR upper bound, 8 KiB direct-mapped D-cache) |
| C CRC32 slice-by-4, 4 KiB | 143.4 | 1,434 | 172 | 24 instr/word (HEUR bubbles), +50% fills (HEUR upper bound) |
| D Fletcher-32 words (lw/addu) | 48.7 | 487 | 58 | 13 instr/line (counted), PHYS fill |
| E Fletcher-64 (ld/daddu) | 43.2 | 432 | 52 | 7 instr/line (counted), PHYS fill |
| F E on 1 of 16 lines (policy) | 2.7 | 27.0 | 3.2 | detects a given bad word with probability 1/16: not a check |
| **RSP lane-sum signature** | n/a | **27.20** | 3.3 | SIM-PIPE +64 clk/tile on the real kernel text x 26,560 tile executions/token (1,328 x 10 x 2) at 62.5 MHz |
| RSP extra output DMA per command | n/a | 0.56 | 0.07 | HEUR 250 clk x 140 commands |
| CPU companion on scales + norms (E on 18,816 B) | 0.59 | 5.90 | 0.7 | as E, 1,176 lines |
| **Recommended total** | | **33.7** | **4.0** | |

RSP details (SIM-PIPE, `rsp_signature()`): the production inner block uses all 32 vector registers (v00-v15 unpack, v16-v23 activations, v24-v27 constants, v28-v31 accumulators). Merging the constants v25-v27 into lanes e1-e3 of v24 and reading them with element broadcast costs +0 clk (827 -> 827) and frees v25-v27 (test: no other use of those registers in the kernel except the two constant-load blocks). Placements tried: one `vaddc` per vand/vmudl quad +64, all four after the first quad +96, spread +112; there are no free VU issue slots in the unpack chain, so each added op costs one cycle. Statically the macro contains no `vadd`/`vsub` reader of VCO, and the signature `vaddc` ops sit outside the existing `vaddc`/`vadd` carry pairs (test). Not established: SP DMA contention, bit-exactness of the merged-constant kernel on Ares/console, IMEM fit of the built kernel (HEUR: +16 instructions static, 64 B, fits the 432 B margin).

Why detect-after-use is acceptable: the signature arrives with the command result, and the CPU does not consume the output before comparing, so a mismatch rolls back one matrix (or one 192-row chunk in the overlap path), not a layer.

## Re-read cost at the observed bound
- Evidence: PHYS 2,816 MiB at (5,4,15,0), 0 bad words, 0 timeouts (soak note lines 13, 38, 42, 47). Rule of three: 3 / 738,197,504 words = 4.06e-9 per word (95% upper bound). Not covered: other units, thermal cold soak, multi-hour duration, PI writes; the check exists precisely because the bound is only 1e-8 class.
- Per record: fast DMA 70.8 ms, slow re-read 93.1 ms (PHYS rates 19.46 and 14.815 MB/s), two timing switches 0.1 ms (HEUR). Worst case 164.0 ms (wait for the in-flight chained next DMA, switch, re-read, restore). Matrix-granularity re-read: 94.4 ms worst, 23.4 ms slow transfer for the largest matrix (needs sub-record DMA control).
- Expected per token: 0.0140 errors x 164.0 = 2.30 ms (record) or 1.32 ms (matrix) at the bound; 0 at the point estimate. One error per 71 tokens at the bound; no bound-worthy rate has been seen.

## Detection strength (theory; no console failure has been observed to calibrate it)
- CRC32: all bursts up to 32 bits, 2^-32 miss for random corruption (not on the recommended path).
- Fletcher-64: any single-word error, position-sensitive (a swap of two different words changes the second sum).
- RSP lane sum (8 lanes x 16 bit, mod 2^16): any single bit or single word error is detected; two errors cancel only inside one lane (miss about 2^-16 for random double errors; at <= 0.0014 errors/pack a double error is a negligible case); a swap of two words 16 B apart in the same lane is NOT detected. The probe tests this swap on purpose and predicts the miss.

## Predictions, written before any probe build (Ares = EMULATOR counts, functional only; console numbers are the later PHYS comparison)
Probe `benchmarks/n64/weight_check_probe`: 6 packs of 1,378,688 B from cart ROM, per check kind K in {crc32 (slice-by-4), fl64, sig16 (the lane sum computed on the CPU, the same value the RSP would produce)}, four phases, injection applied only through the test flag after the DMA; ground truth = the ROM regenerates the PRNG payload and counts residual mismatching words.
| Phase | Injection | Predicted counts per kind |
|---|---|---|
| C clean | none | packs 6, detected 0, rereads 0, undetected 0, false positives 0 |
| R recover | 1-bit flip on packs 1 and 3, first read only | detected 2, rereads 2, recovered 2, undetected 0, timing readback (5,4,15,0) after each recovery |
| U unrecoverable | flip on pack 4 on both reads | packs read 5, detected 1, rereads 1, recovered 0, failed 1, stream stops, PI restored to (5,5,15,1) |
| M modes | pack 0 1-bit flip, pack 1 stale word (word i := word i-1), pack 2 swap of words i and i+4 | crc32 and fl64: detected 3, recovered 3, undetected 0; **sig16: detected 2, recovered 2, undetected 1 (the swap)** |
Host oracle (native C of the same check headers vs Python `zlib.crc32` and reference Fletcher/lane sums on the generated payload) must reproduce the check values and the detection matrix exactly. Console (later, HIL lock, strict verifier; HEUR until run): fl64 about 43 ms/pack, slice-by-4 CRC32 about 143 ms/pack (range 37 ms read floor to 153 ms at the new-row fill), recovery event about 164 ms from detection to restored fast timing plus one verify.

## What this does not establish
No ROM, kernel or console run exists yet: the +64 clk/tile and the 4.0% total are instruction-path SIM and HEUR sums; the bit-exact merged-constant kernel, SP DMA contention, CPU/RSP overlap of the companion check (Tick has no CPU/RSP concurrency; the CPU figures above are fully exposed upper bounds, a hidden fraction would need a console arm) and the rollback path in the overlap code are open. The probe validates the detect, re-read at slow timing, recover protocol and the check functions; the kernel signature is the next build.

## Update 2026-10-24 ~8:45 PM PDT: probe results
Ares run (031a27a2): 12 of 12 predicted cells match (EMULATOR counts). Physical console run (same ROM): 12 of 12 cells match, and the CPU prices are measured: Fletcher-64 40.7 ms/pack (HEUR 43.2), CRC32 slice-by-4 178.4 ms/pack (HEUR 143.4, outside the stated range), recommendation unchanged. See `2026-10-24_fast_pi_per_pack_check_console_v1.md`.

## Update 2026-10-24 ~9:0x PM PDT: RSP lane-sum kernel body now PHYS
The SIM-PIPE +64 clk/tile for the lane-sum signature is confirmed on the console (+64.06 +/- 0.04, DMA-free harness; 27.22 ms/token kernel-body price). Everything about integration into the real streaming loop stays open as listed above. See `2026-10-24_rsp_lane_sum_kernel_physical_v1.md`.
