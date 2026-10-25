# Fast-PI per-pack weight check, production-path integration: design, placement and registered prediction v1 (t64-codesign, 2026-10-24 9:12 PM PDT)

Written and committed BEFORE any edit to the streaming ROM source, the builder or the RSP kernel. Owner decision (selector 2026-10-24, "Per-pack CRC + re-read"): production ROMs verify every weight pack and re-read at the slow timing (5,5,15,1) on mismatch; fast PI (5,4,15,0) to production is the immediate priority. Earlier steps: pricing `2026-10-24_fast_pi_per_pack_check_design_v1.md`, protocol on the console `..._console_v1.md`, lane-sum kernel body on the console `2026-10-24_rsp_lane_sum_kernel_physical_v1.md` (+64.06 +/- 0.04 clk/tile). This note fixes what is built, where each piece goes, what each outcome must be, and the whole-token cost prediction. Labels: SOURCE (file), PHYS (console), SIM-TICK (frozen Tick), HEUR (assumption), EMU (Ares).

## Corrections to earlier numbers (found while reading the code)
1. **120 GEMV commands and 25,920 tiles per token, not 140 and 26,560.** `e2e_core.c` `e_step` runs Wk and Wv only when `r == 0` (first loop); the second loop of every pack runs 5 matrices (Wq, Wo, Wg, Wu, Wd). Per pack 1,328 + 1,264 = 2,592 tiles, 10 packs = 25,920 tiles/token. The Tick calibration agrees (480 streamed GEMV commands in 4 program tokens = 120/token; the head GEMV is excluded). The kernel-body price at +64.06 clk/tile is therefore **26.57 ms/token** (not 27.22).
2. **Every matrix is still checked at least once per pack** (loop 0 runs all seven), so the per-pack guarantee holds; loop-1 commands re-verify five of seven and also catch corruption that appears in RDRAM between loops.
3. The production kernel is `sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S`; it assembles to the same 916 instruction words as the probe's prod overlay (commit 36198e99), so the PHYS +64.06 transfers.

## What gets built (default OFF; identical when off)
Opt-in flag `X5V6_WCHECK` (Makefile `X5V6_WCHECK ?= 0` + `-DX5V6_WCHECK=1`; builder stages and strips the guarded blocks the way `staged_source`/`strip_*_optin` already do for `X5V6_OVERLAP`). First variant base: the PLAIN fast control (Private `heldout_x5_v6_overlap/builds_ctrl_v2/g5l2`, ROM ac6fbcdd, G5 L2, F=1344, real Engram, SD hold). The overlap ROM (192-row chunked commands) is a follow-up.

### 1. RSP kernel (generated, not hand-edited)
`benchmarks/n64/wcheck_v1/lanesum_dmaout_transform.py` turns the SOL5 production file into the check kernel deterministically (same provenance pattern as `lanesum_transform.py`):
- constants merged into lanes e0..e3 of `$v24` (free `$v25..$v27`, +0 clk), `vaddc` signature accumulation into `$v25/$v26/$v27` (+64 clk per tile), accumulators zeroed at command start, three `sqv` to `GV_SIG` (= `GV_STATE + 0xD10`, `GV_STATE` grows 0xD10 -> 0xD40);
- NEW in this integration: the 8th command word (`CMD_ADDR(28)`, unused today) carries the RDRAM pointer of a 48 B signature buffer; the kernel saves it at entry to `GV_PARAM+36` and, after the last output chunk, issues `DMAOutAsync` of 48 B from `GV_SIG` before the existing final `DMAWaitIdle`. No new wait is added.
- **Predicted build sizes (registered):** IMEM text 3,744 B (probe) + 24..40 B = **3,768..3,784 B**, hard limit 4,096 B; DMEM data **4,032 B** unchanged (the 48 B signature fits the 0xD40 state already counted); rspq saved-state DMA grows by 48 B (cost in the overlay row below).
- The CPU passes `w7_phys24(wc_sig)` as the last `rspq_write` argument (today `0`); `wc_sig` is a 16-byte-aligned 48 B RDRAM buffer. After `rspq_wait` the CPU does `kernel_cache_inv(wc_sig, 48)` and compares the three vectors lane by lane with the directory value. Matrix identity: `m` points into `model.w[global_layer][mat]` (`static e_model model`, `x5v6_main.c:115`), so `idx = m - &model.w[0][0]`, `global_layer = idx / E_NMAT`, `mat = idx % E_NMAT`; pointers outside that array (the resident embedding/head) skip the check. `k = ring_load_id(stream.model_pass_index, global_layer / LAYERS_PER_GROUP, global_layer % LAYERS_PER_GROUP)`.

### 2. Builder: per-record check directory (`scripts/build_heldout_x5_v6.py`)
- Appended at the end of each `x5v6_core_N.bin` (64 B aligned); pointer in the free header bytes 32..39 (offset u32, count u32), magic `T64WCK01` at 40..47; the existing parse (magic `T64X5G02`, layers at 8, entries from 16) is untouched, so a WCHECK-off ROM reads the same file prefix.
- Per layer record 352 B: seven 48 B expected lane-sum signatures (v25, v26, v27 lanes, big-endian halfwords, the register mapping `n % 4 -> {25, 26, 27, 26}` over 16-byte code vectors, proven by `sigref.py` and Ares) + one 8 B Fletcher-64 over, in order, the seven scale ranges (10,624 B) and the CPU tail from `layer_cpu_off()` to the record end (8,192 B) = 18,816 B; padded to 352.
- Read once in `load_core_directory` (2 x 352 B per group, 3,520 B BSS in total). Cart growth 704 B per core file.

### 3. CPU side (`heldout_x5_v6/x5v6_wcheck.h`, under `#if X5V6_WCHECK`)
- Fletcher-64 reused from the probe (`weight_check_probe/wc_checks.h`, PHYS 29.54 ns/B).
- **Pack check** at finalize: after `chain_cache_finalize(k)` (irq path) or `fence_pending` (poll path), before `map_stream_layer`; needs one extra `data_cache_hit_invalidate` over the seven scale ranges (today only the CPU tail is invalidated). Mismatch -> recovery.
- **Command check** in `rsp_gemv` after `rspq_wait` and before `unpack_dots`: compare signature; mismatch -> recovery, then re-submit the SAME command and compare again.
- **Recovery** (`wc_reread(k)`): `chain_quiesce()` (stop issuing, wait for the in-flight next-pack DMA, 500 ms bound) -> `x5_pi_fast_set(false)` -> `dma_read_async` + `dma_wait` of the same pack into `slot_ptr(k)` -> invalidate the CPU tail and scale ranges -> CPU Fletcher on the fresh data -> `x5_pi_fast_set(true)` -> `chain_resume()`. The completion interrupt of the recovery DMA reaches `w7_chain_isr` with `pending == 0` and is counted `isr_stale` (verified in `x5v6_chain.h`). A second mismatch on the re-read data is a hard failure: counter `wc_fail`, `X5_STEP_FAIL("wcheck_unrecoverable", ...)`, PI timing restored to (5,5,15,1). The ring slot stays held during recovery (freed only after loop 1), and the re-read replaces the whole pack, so matrices already verified are re-fetched identically.
- Counters in the SRAM/USB summary line: `wc_packs`, `wc_cmds`, `wc_cpu_mismatch`, `wc_sig_mismatch`, `wc_rereads`, `wc_recovered`, `wc_fail`, `wc_inject`.
- **Fault injection** (build flag `X5V6_WCHECK_INJECT=<mode>`, default none; separate ROM so the clean ROM carries no injection code): after the pack is finalized the ROM flips one word through the uncached alias at a flag-chosen (token, pack, region, offset) once; modes: `code` (a code word of a chosen matrix), `scale`, `norm`, `embed`, `late` (code word flipped between loop 0 and loop 1 of a pack), `persist` (re-applied after the re-read: must end in the hard failure). Ground truth is the unmodified production logits CRC list.

### 4. Not covered (explicit)
Resident embedding/head/Engram tables, SD-streamed data, MoE two-DMA packs, the overlap-chunk path, the lane-sum blind spot (two words 16 B apart swapped, measured miss in the probe: the Fletcher on non-code ranges has no such blind spot), cold-start (owner skipped), long-duration/thermal soak (the check exists for it).

## Prediction (registered; nothing built yet)
Whole-token cost = ROM with check minus plain fast control ROM, same session, paired. All components are added work on the token's critical path; Tick confirms (RSP-bound, `fence_block` 0): `python3 -m codesign.event_sim.weight_check_integration_price_v1` (5 tests; results `codesign/event_sim/results/weight_check_integration_price_v1.json`).

| Component | ms/token | Basis |
|---|---|---|
| RSP lane-sum signature, 25,920 tiles x 64.06 clk | 26.53 | PHYS clk/tile x SOURCE tile count (Tick arm 26.525) |
| Signature DMA out, 120 commands x 250 clk | 0.48 | HEUR, band 100..400 clk = 0.19..0.77 |
| CPU signature read-back + compare, 120 x 1.5 us | 0.18 | HEUR |
| CPU Fletcher-64 18,816 B/pack + scale invalidate | 6.18 | PHYS 29.54 ns/B, PHYS 94 ns per 16 B line |
| Overlay saved-state +48 B | ~0.1 | HEUR, not in Tick |
| Re-read at the point estimate | 0 | PHYS 2,816 MiB fast with 0 errors; 2.3 ms/token at the 4.06e-9 bound |
| **SIM-TICK total** | **33.37** | all arm; sensitivity: DMA 100 clk 33.08, 400 clk 33.66, CPU +30% 35.23 |

**Registered point: +33.4 ms/token over the plain fast control (835.5 ms/token PHYS hold), i.e. about 868.9 ms/token, 4.0%.**
Decision rules for the console delta (mean of the paired ABBA differences, strict verifier PASS on every run):
- HIT: +28.4 .. +38.4 ms/token (point +/- 15%).
- Structure-OK: +20 .. +50 (the sum of parts is right to a factor the physics explains).
- Below +28.4: hiding or overlap I did not model (favourable); above +38.4: unmodelled cost, candidates in order: SP-DMA contention between the signature DMA and the activation/scale DMAs, rspq state-save growth, the extra invalidate, CPU stalls in the compare. Whatever the result, the number reported is the measured one.

### Functional predictions for the Ares run (EMU counts; each is a cell in the result table)
Tokens: logits CRC32 and token ids equal to the production ROM (`expected.json` of ac6fbcdd) in every cell that ends in recovery.
| Cell | Injection | wc_sig_mismatch | wc_cpu_mismatch | wc_rereads | wc_recovered | wc_fail | tokens |
|---|---|---|---|---|---|---|---|
| clean | none | 0 | 0 | 0 | 0 | 0 | equal |
| code | one bit of a Wo code word, pack 3, token 1, loop 0 | 1 | 0 | 1 | 1 | 0 | equal |
| scale | one scale word, pack 2, token 1 | 0 | 1 | 1 | 1 | 0 | equal |
| norm | one attn_norm word, pack 5, token 1 | 0 | 1 | 1 | 1 | 0 | equal |
| embed | one step-embed word, pack 4, token 1 | 0 | 1 | 1 | 1 | 0 | equal |
| late | code word of Wd flipped between loop 0 and loop 1, pack 6 | 1 | 0 | 1 | 1 | 0 | equal |
| persist | code word flipped on first read and again after the re-read | 1 | 0 | 1 | 0 | 1 | run stops with the failure record |
Counts per clean token: wc_packs 10, wc_cmds 120. Ares does not model PI timing, so the timing readback after recovery ((5,4,15,0) restored) is checked as a counter of `x5_pi_fast_set` calls and, on the console, by the register read-back that function already performs. ROM sizes: IMEM/DMEM per the build-size line above; cart growth 704 B per core file.

## Plan after this note (each step is its own committed unit, exact pathspecs)
1. Leased worktree (`wt.py new`, lane t64-codesign, task wcheck-integration); builder + kernel transform + `x5v6_wcheck.h` + host oracle (native C of the check functions and a Python golden of the directory) + Ares runs for the seven cells; results note with the table above filled in.
2. One HIL console session from the leased worktree: plain fast control, check ROM clean, check ROM with the `code` injection; ABBA over the control and the clean check ROM; strict verifier PASS required; no power cycle or cold-start repeat (owner decision 2026-10-24).
3. Result note against this prediction, cursor and log, cherry-pick -x to main, worktree retired.
Fallback if the 4,096 B IMEM limit is exceeded: drop the in-kernel DMA out and read the 48 B from DMEM with the CPU after `rspq_wait` (registered here as the alternative, not the plan).
