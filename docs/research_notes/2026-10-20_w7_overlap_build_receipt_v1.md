# W7 overlap probe build receipt

## Deviations and limits

- Scored `p3_cpu_share` follows the 2026-10-20 amendment: gate/up use 32 CPU rows every recurrent pass; Q/output/down use them on loops 0 and 2; K/V stay RSP-only. That is 786,432 CPU MACs/token, 1.5% below the exact 1/32 target of 798,720. `p3_cpu_rows32` is included as an extra, unscored control.
- The builder aligns the generated `attention` function to 4 KiB to keep `attention:lrintf` out of aliasing I-cache lines. This changes code placement only; arithmetic is unchanged.
- P5 cache invalidation runs in the main thread after the PI completion state is finalized. Single-word poll guards let the PI ISR defer to main polling without globally masking interrupts, keeping the CART IRQ enabled.
- This was a build and host-test task. No console, cart, USB, serial, SD, HIL capture, or physical measurement was performed. The physical runner was only invoked with `--help` to inspect its CLI; argument parsing exited before `live.guard()` or any device code.
- RDRAM figures below are build-time estimates. Per-case physical high-water and P4 contention rates remain to be captured on hardware.

## Sources and commits

Source base: accepted X5 v3 lineage at `8e73370`; seed `20261019`; prompt length 128 (127 prefill tokens + 1 decoded token). Current SC64 recovery source is `f9f8d2aa5721c77e3f1bb01fb030542de86d59da` or later. The builder verified that staged `sc64aux.[ch]`, `crash_recovery.[ch]`, and `hardware_telemetry.[ch]` match the live repository files byte-for-byte.

W7 commits:

- `44f459a` — W7 ROM sources, builder, runner, host tests, and capture verifier.
- `c0eb630` — native C counter update fix.
- `5e97354`, `0a584ab` — generated attention alignment and compiler-correct attribute syntax.
- `9293952` — full-content ROM asset location and shared-prefix regression test.
- `6fcb844`, `b0a8b19` — keep CART IRQ enabled during PI polling; add the P4 poll flag.
- The receipt is committed separately.

The final artifacts are in `/Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_a_v1/` and `build_b_v1/`. Failed and superseded build attempts remain archived beside that directory with explanatory notes; use only the final `build_a_v1` and `build_b_v1` directories for any later HIL work.

| ROM | ROM build ID | Bytes | SHA-256 (`zhash`) | Host oracle expected |
|---|---|---:|---|---|
| A | `t64rom1:w7ab4a1aabecda3d59010fa` | 16,957,440 | `f0a2ef5e788acc0acaa7853a3747d8ba08cd783a89d3a56562492faf92aae186` | token 2466, CRC32 `f296bd83` |
| B | `t64rom1:w7b52b1ba744be13b7323f2` | 9,240,576 | `34152a9e7b98ae259c940a86d27ffe971bb2e9d19019b9547d921e7be1798fe0` | token 1441, CRC32 `5cd33d22` |

ROM A host arithmetic checks ran each schedule for all 128 prompt tokens and matched the control token and logits CRC. ROM B keeps the X5 v3 arithmetic and ring order; P5 changes only PI issue timing. Both manifests identify physical upload and measurement as false.

## ROM A decode schedules

Counts below are for the one-token decode scope and are checked exactly by the capture verifier. `head` is the tied vocabulary projection.

| Case | Schedule | GEMV / head / key / value commands | RSP waits | CPU-owned rows/token |
|---|---|---:|---:|---|
| `ctrl_resident` | Unchanged resident control | 66 / 1 / 96 / 96 | 91 | 0 |
| `p1_head_pipe` | Per head: K(h), softmax(h), V(h); overlap V(h−1) with K(h+1) | 66 / 1 / 96 / 96 | 259 | 0 |
| `p2_ffn_chunk` | Four 256-row gate/up chunks; CPU epilogue + SwiGLU(chunk k) overlaps queued RSP work | 138 / 1 / 96 / 96 | 115 | 0 |
| `p3_cpu_share` | Scored CPU tail share per amendment; tied head remains RSP-only | 90 / 1 / 96 / 96 | 115 | 1,344 rows across decode |
| `p6_head_ffn` | P1 and P2 together | 138 / 1 / 96 / 96 | 283 | 0 |
| `p3_cpu_rows32` | Extra unscored control: CPU owns 32 rows on every body GEMV invocation | 66 / 1 / 96 / 96 | 91 | 2,112 rows across decode |

P3 row totals by matrix (`wq,wk,wv,wo,wg,wu,wd`): scored plan `192,0,0,192,384,384,192`; extra control `384,96,96,384,384,384,384`. The scored plan is 786,432 CPU MACs/token; the extra control is 1,277,952 CPU MACs/token.

## ROM B streaming and contention schedules

| Case | Schedule and expected counters |
|---|---|
| `x5g3_ring_cr` | X5 v3 polling-ring control; 768 PI transfers, 868,614,144 total PI bytes, maximum one DMA in flight. |
| `p5_ring_irq` | Same load queue, ring slot rule and one-DMA bound; issue the next load from the PI completion ISR when its slot is free, with main-thread polling fallback. Verifier requires `isr_issued > 0`. |
| P4 matrix | Synthetic RSP 1024×512 INT4 GEMV (`R`), 64 KiB CPU streaming loop (`Cm`), and chained 64 KiB PI DMA (`P`); 7 combinations × 5 distinct one-second Count windows, 200 ms warm-up. The verifier reports each component's rate as a percentage of its standalone rate by window and median. |

The matrix is `R`, `Cm`, `P`, `R+Cm`, `R+P`, `Cm+P`, and `R+Cm+P`. The ROM checks the standalone RSP result against the CPU kernel before the windows. P4 raw rates and percentages are intentionally not reported as measured until the ROM runs on hardware.

## Shared-buffer and cache protection

- **All ROM A GEMVs:** CPU-written activation codes and group sums are written back before the RSP reads them. The RSP output buffer is separate from the input and CPU scratch; after the matching wait/syncpoint, only the exact output range is invalidated before CPU unpack/read. KV banks and query/value codes are written back before RSP reads; the CPU does not modify those cache lines while commands are in flight.
- **P1:** Each head has separate `raw_k[h]` (512 B) and `raw_v[h]` (256 B) output slices. Per-head syncpoints complete before invalidating and reading the exact slice. CPU-written `wcodes[h]` is written back before V(h) reads it. K and V use separate guarded buffers, so V(h−1) and K(h+1) cannot overwrite each other's outputs.
- **P2:** Gate and up outputs occupy distinct halves of `raw_f` (4 KiB each). Each 256-row chunk owns a disjoint 1 KiB output slice; that slice is invalidated after its completion syncpoint before CPU epilogue/SwiGLU reads it. Activation and sums are written back before chunk commands and remain read-only until the down projection.
- **P3:** Each split weight blob stores independently tiled RSP rows followed by an independently tiled 32-row CPU block. CPU and RSP write disjoint output rows. RSP rows are invalidated after completion before unpack; when both blocks run on the RSP, the first block is waited and unpacked before scratch is reused for the second command.
- **A guards:** `raw` is inside a 64-byte aligned `0xA5` guarded allocation; `raw_k`, `raw_v`, and `raw_f` are in a separate 64-byte aligned guarded block. Initial writeback/invalidate and post-case sentinel checks cover the buffers.
- **B ring/P5:** Three aligned PI slots are initialized with writeback/invalidate. No CPU access occurs to an in-flight slot. After completion, the main thread invalidates only the CPU-readable layer range beginning at `cpu_off`, then maps the norm and step-embedding fields; RSP reads the packed codes/scales after DMA completion. The existing ring slot-use rule prevents reuse until both recurrent loops have consumed the slot. `raw` has guard bytes checked after the case.
- **B P4:** RSP weights/activation/sums are written back before the synthetic run; the CPU `Cm` array and PI destination buffer occupy separate aligned ranges. PI and RSP output buffers are not read or rewritten by CPU code while their engines are using them. P4's 400,640-byte heap block is initialized before the windows and includes a checked RSP output guard.

## P5 and SC64 CART IRQ interaction

The final W7B source uses no global `disable_interrupts()` span. A single-word `p5_polling` flag prevents the PI callback from racing the main fallback poll; if set, the callback returns and main checks PI status and completes the queue. P5's PI ISR uses direct PI register writes rather than libdragon DMA helpers. It records completion and may issue the next load, but cache invalidation happens in main after `finalized`, before layer mapping. P4 uses the same kind of poll ownership flag. Thus the CART IRQ remains enabled throughout both experiments.

The current `sc64aux_cart_interrupt()` waits up to 50 ms for PI to become idle, then resets PI and performs a bounded SC64-ID handshake (up to 10 ms) before reading AUX. If an AUX event resets a longer active DMA, that run is invalid and must fail the capture's case/status or token/CRC checks. The ROM polls AUX between prefill/decode steps, and no host AUX ping is planned in a timed window. Before USB/PI output, P5 quiesces the chain and verifies it is idle. The libdragon PI interrupt dispatcher clears the PI source before calling the registered handler, so the main polling fallback remains responsible for a completion whose callback deferred while `p5_polling` was set.

## I-cache, RDRAM, session, and telemetry budgets

The required `attention:lrintf` I-cache alias check passed for both final ELFs:

- A: `attention` 0x80015000 (2,180 B); `lrintf` 0x80000870 (228 B); zero overlapping lines.
- B: `attention` 0x80016000 (2,180 B); `lrintf` 0x80000870 (228 B); zero overlapping lines.

The static hot-set audit is a whole-function over-approximation, not a timing measurement. A reports 33 functions, 484 distinct lines (15,488 B of 16 KiB) and call-edge overlaps `rsp_val`/`rspq_next_buffer` (18 lines) and `attention`/`e_step` (4 lines). B reports 33 functions, 462 distinct lines (14,784 B) and `lrintf`/`t64_swiglu` (6 lines). These audit findings are preserved for later physical correlation.

| Scope | Estimated live RDRAM | 7,597,480 B safety limit |
|---|---:|---:|
| Each ROM A decoder case | 6,066,688 B (largest weight blob + 512,000 B state allowance) | 1,530,792 B estimated margin |
| `x5g3_ring_cr` and `p5_ring_irq` | 6,053,440 B (resident asset + 3 largest ring slots + 512,000 B state allowance) | 1,544,040 B estimated margin |
| P4 contention matrix | 400,640 B allocated synthetic heap, plus static state within the 512,000 B allowance | Runtime high-water still needs HIL |

The ROMs log per-case/global RDRAM high-water, and the verifier rejects any case at or above 7,597,480 B. These estimates do not replace those physical measurements.

| ROM | Estimated session | Estimated telemetry SRAM | Budget |
|---|---:|---:|---:|
| A | 560 s | 11,000 B | 31,900 B |
| B | 310 s | 18,000 B | 31,900 B |

Both estimated sessions are below the 900-second limit. The verifier rejects `T64HW,TRUNCATED`; every timed window records a zero print count.

## Verification

- `.venv/bin/pytest -q experiments/t64_quality/test_w7_overlap_v1.py` → **5 passed**.
- Builder compiled both native MIPS ROMs, patched/verified the `NZL` 32 KiB SRAM header, checked ROM/ELF manifests and unique full-blob asset locations, and recorded toolchain hashes.
- Host arithmetic checker: control, P1, P2, scored P3, P6, and P3 rows32 all **PASS**, each for 128 tokens with token 2466 / CRC `f296bd83`.
- Both required I-cache alias checks passed. The hot-set reports are stored with each build manifest/output.
- Staged telemetry, SC64 AUX, and crash-recovery copies matched live sources; `sc64aux.c` revision was `f9f8d2aa5721c77e3f1bb01fb030542de86d59da`.
- No physical capture, upload, or measurement was performed. These are built probes with host-correctness evidence only.

## Future HIL commands

Run each separately under the SC64 session protocol, using three sessions per ROM as planned. These commands are recorded for the later hardware operator and were not executed in this task:

```bash
python3 scripts/run_w7_overlap_v1_physical.py --rom a --build /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_a_v1 --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/<session>
python3 scripts/run_w7_overlap_v1_physical.py --rom b --build /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_b_v1 --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/<session>
```

## Addendum 2026-10-20: SRAM verification fix

The original physical runner validated `guest_usb.log`, which contains only the USB-mirrored `ERROR,`/`STATUS,` records and
omits the `T64BENCH,` records needed to verify W7 cases and P4 windows. The runner now decodes the saved
`capture/telemetry.sav` through the CRC-checked T64HW02 reader, validates that payload, saves it as `telemetry.txt`, and
stores SRAM metadata and per-case timing reductions in `strict.json`. The USB log remains the in-run fast-fail source.
The verifier accepts either `--sram PATH` or already decoded `--text PATH`; `--aggregate` refuses failed captures and reports
per-case session values, medians and spreads, plus ROM B P4 medians. Code fix commit: `dd4a009`.

- Test: `.venv/bin/pytest -q experiments/t64_quality/test_w7_overlap_v1.py` → **8 passed in 0.50s**.
- ROM A `zhash`: `f0a2ef5e788acc0acaa7853a3747d8ba08cd783a89d3a56562492faf92aae186` (matches the table above).
- ROM B `zhash`: `34152a9e7b98ae259c940a86d27ffe971bb2e9d19019b9547d921e7be1798fe0` (matches the table above).
- ROMs and build directories are unchanged; these hashes were rechecked against the receipt table.

Updated HIL commands (run each ROM command in three separate sessions with unique output directories):

```bash
python3 scripts/run_w7_overlap_v1_physical.py --rom a --build /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_a_v1 --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/<a-session-1>
python3 scripts/run_w7_overlap_v1_physical.py --rom b --build /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_b_v1 --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/<b-session-1>
python3 experiments/t64_quality/verify_w7_overlap_v1.py --aggregate /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/<a-s1> <a-s2> <a-s3> --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/summary_a.json
python3 experiments/t64_quality/verify_w7_overlap_v1.py --aggregate /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/<b-s1> <b-s2> <b-s3> --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/summary_b.json
```

## Addendum 2026-10-20: ROM B v2 P5 correctness and runner failure capture

Evidence class: source audit, deterministic host schedule/reset model, and native ROM build. **No SC64/N64 operation or
physical measurement was performed.** ROM A and its source/build directory were not changed.

### P5 root-cause audit (candidates a-f)

- **(a) Main/ISR shared state — real race exposure, guarded.** P5's ISR reads ring.finished[] and chain state while main
  previously changed ring pass state, chain.stopped, and statistics without masking. ring_pass_start plus its immediate
  chain poll, ring_token_end plus poll, stop/resume, and the short shared-stat updates now run with interrupts masked.
  Each region performs one state transition/poll attempt and contains no PI-busy spin. The pending PI IRQ is delivered after
  interrupts are re-enabled. info[] ownership follows the ring lease: the ISR writes issue/completion fields; main writes
  post-cache timing only after finalized, before the slot can be retired and reissued.
- **(b) Pre-DMA D-cache — no dirty slot writer found; post-DMA range invalidation is safe.** The complete three-slot buffer
  receives writeback+invalidate before first issue. During use, map_stream_layer reads norm/embed fields and writes model
  metadata/pointers; no code writes slot memory. RSP GEMV reads code/scale ranges, and CPU cache maintenance invalidates the
  CPU-readable suffix after DMA. This matches the passing polling control's post-DMA-only policy. No per-retire cache op is
  needed given the audited absence of slot writes.
- **(c) p5_polling — performance-only lost-IRQ window in v1, removed.** The callback could return after libdragon had
  acknowledged the PI source; main polling still observed completion, so the flag did not explain partial data. Main now
  masks interrupts during poll instead, allowing a pending PI callback to run after re-enable.
- **(d) DMA vs IO busy — real inconsistency, fixed in P5 and P4.** Completion and issue checks now treat both PI DMA_BUSY
  and PI IO_BUSY as busy. A start callback that observes either bit defers without advancing the queue or aborting; the main
  service point retries. P4 uses the same bounded one-shot defer behavior and masks its short shared-state poll/update.
- **(e) SC64 CART IRQ PI reset — real partial-DMA hazard, detected fail-closed.** sc64aux_cart_interrupt in
  benchmarks/n64/sc64aux.c waits at most SC64AUX_IRQ_DMA_WAIT_MS (50 ms by default), then calls
  sc64aux_prepare_recovery_io, which resets PI and clears its interrupt. In v1, status becoming idle could therefore look
  like successful completion. The recovery-I/O path now increments a volatile PI-reset counter. P5 and P4 snapshot it at DMA
  issue and keep the transfer busy if it changes, so reset-truncated data is never finalized or counted as a completed DMA.
  Bounded P5/P4 timeouts then fail the case. The load is not retried; the run is explicitly rejected rather than exposing
  partial bytes as valid model data.
- **(f) Slot reuse vs RSP — no early reuse found.** Every streamed codes/scales read is through rsp_gemv, which flushes
  and waits for its RSPQ completion before returning. The layer's down-projection GEMV is the last slot-backed operation
  in the layer pass and also waits before the next prepare_layer can call ring_pass_start and retire the slot. Other
  attention/FFN helpers use resident activations/weights or complete their GEMV callback before return. Thus P5's earlier
  DMA issue after retirement cannot overlap an RSP read from the retired slot.

### Verification and ROM B v2 artifact

- Randomized host schedule test covers all 128 prompt tokens / 768 loads and injects simulated ISR progress at modeled main
  statement boundaries. Slot ownership is checked at DMA issue; every finalized load remains in queue order and at most one
  DMA is active. **v2: PASS.** A reset-interruption counterexample models a PI reset that makes status idle: the v1
  DMA-bit-only callback finalizes the partial load (**v1 invariant failure reproduced**); the reset-epoch callback keeps it
  pending and unfinalized.
- .venv/bin/pytest -q experiments/t64_quality/test_w7_overlap_v1.py → **10 passed in 0.44s**.
- C schedule host test → **w7 schedule tests: PASS**. Host arithmetic check → **control PASS, 128 tokens, token 1441,
  CRC 5cd33d22**. Both x5g3_ring_cr and p5_ring_irq retain token 1441 / CRC 5cd33d22; P4 arithmetic was not changed.
- ROM B v2: /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_b_v2/w7_overlap_b.z64; build ID
  t64rom1:w7bea6010d38162bac190be; zhash
  bca2cf4e227b74986125a3f2e9dfe917df724cb671c5a9a2866322fcd841189e.
- Existing builder verified staged sc64aux.[ch], crash_recovery.[ch], and hardware_telemetry.[ch] byte identity against
  live sources. The attention:lrintf I-cache alias check passed (attention 0x80016000, lrintf 0x80000870, no overlap).
  Conservative RDRAM estimate: **6,053,440 B**, below the 7,597,480 B safety limit. Build manifest records upload and
  physical measurement as false.
- Runner now retains guest ERROR/failed STATUS records while waiting for the terminal SRAM-save marker or session budget,
  captures SRAM, writes telemetry.txt and strict.json with passed: false and merged errors, then exits nonzero. If bounded
  SRAM download or CRC decoding fails, it still writes strict.json as failed with the guest and capture errors. Guest CRASH
  handling remains immediate. Focused tests cover guest-error merging and failure-artifact creation.

### Authorized follow-up HIL commands (each separately, under the SC64 session protocol)

```bash
python3 scripts/run_w7_overlap_v1_physical.py --rom b --build /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_b_v2 --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/20261020_b_v2_s1
python3 scripts/run_w7_overlap_v1_physical.py --rom b --build /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_b_v2 --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/20261020_b_v2_s2
python3 scripts/run_w7_overlap_v1_physical.py --rom b --build /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_b_v2 --output /Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/20261020_b_v2_s3
```

Not done: physical B v2 x3 captures and resulting MEASURED-PHYS comparison remain for the console operator; this task had
no console access and did not acquire the SC64 lock.

## Review (t64-codesign, 2026-10-20)

Reviewer: T64 Co-design Lead (Opus 5.5), by reading `44f459a..b0a8b19` (ROMs) and `dd4a009`/`6380516` (verifier fix). No hardware
was used for the review.

Checked and matching the task:

- P1 head pipelining: queue order K0 K1|V0 K2|..., qcodes written back in `S_AQUANT` before the hook, per-head `raw_k`/`raw_v`
  slices, `wcodes[h]` written back before V(h).
- P2 FFN chunking: 8 commands with matching chunk slices. P3 op order follows `e_step` (loop outer, layer inner, K/V on loop 0);
  plan counts re-derived by hand (gemv 66/66/138/90/138/66, waits 91/259/115/115/283/91, P3 786,432 CPU MACs) all match.
- P5: ISR defers through `p5_polling`, `ring.finished[]` is single-word, cache invalidate happens in main after finalize, and the
  chain is quiesced before every USB print. P4 re-checks under its guard. `abort()` is interposed by crash_recovery (bounded
  poll + self-reboot).
- Reducer: `E2E_TOK.ticks` is one decoded token's timed window (`w7a_main.c` run_case, t0..t1 around one `e_step`), and
  `repetitions_per_case` = 1 in both manifests, so reducing rep 0 to `ms_per_decoded_token` is correct.

Findings:

1. BLOCKER (fixed in `dd4a009`): the runner validated `guest_usb.log`, but `T64BENCH` lines go only to SRAM telemetry (USB
   mirrors ERROR/STATUS only), so every run would have failed. The runner now decodes `capture/telemetry.sav` with
   `read_crc_checked_payload` and validates that text; tests cover a synthetic SRAM envelope, USB-only text (rejected) and CRC
   mismatch (rejected). `.venv/bin/pytest -q experiments/t64_quality/test_w7_overlap_v1.py`: 8 passed.
2. Non-blocking, deferred to v2: the P5/P4 ISR and poll paths check DMA-busy only, while the issue path aborts on DMA|IO busy. An
   async `io_write` right before an issue (only possible after a host AUX message mid-run) would abort, which goes to the
   crash poll and self-reboot: fail-safe, not a hang. v2: check both bits or wait on IO-busy with a bound.
3. Non-blocking: if `case_summary` raises after the verifier passes, the runner exits before writing `strict.json`;
   `telemetry.txt` and `capture/telemetry.sav` remain, so `--sram` can recompute offline.

Verdict: safe to run under `sc64_session`. Console runs follow the owner's 10:53 selector ("Run once fix lands").

## Review of ROM B v2 (t64-codesign, 2026-10-20 11:5x)

Read `105a314` (ROM + chain + sc64aux counter), `fb1c712`, `5754968`. Accepted: issue/complete defer on DMA|IO busy (no
abort); interrupts masked only around one ring/chain transition or one poll attempt, no spin inside; the ISR is no longer
dropped during a main poll; a PI reset (sc64aux counter epoch) keeps the load pending, so it fails closed (P5 wait timeout)
instead of finalizing partial bytes; first in-window error latched and printed with a chain-state line after the window;
runner captures SRAM after a guest ERROR. `sc64aux.c` only gains a read-only reset counter (no behavior change for other ROMs;
their staged-copy identity checks will need restaging on the next build).

Not proven: the B3 cause. (e) needs a CART IRQ mid-run, and the host sends no AUX traffic during a run (only the pre-upload
ping); the v1 interleaving test did not reproduce a failure for (a). ROM B v1 P5 failed 1 of 8 sessions (B1-B8, B4-B8 run
11:30-11:44, all passed), so 3 passing v2 sessions are weak evidence (0.67 chance even if nothing changed); plan ~16 v2
sessions. Minor: `P5_ERROR_STATE` omits the reset counter (inferable from pending=1 with an idle status); P4's P stream can
now restart from a poll after a deferred start, so P4 v2 is not decimal-comparable with v1.
