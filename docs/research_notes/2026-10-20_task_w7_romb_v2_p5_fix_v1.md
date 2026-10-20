# Task: W7 ROM B v2, P5 correctness fix + error latching (from t64-codesign, 2026-10-20)

Owner selector 11:3x PDT: "Fix P5, then B x3" (desc: "A worker builds ROM B v2: it records the first error inside the timed
window, guards the ring update from the PI interrupt and checks both busy bits. The runner also saves SRAM telemetry after a
guest error. I review the diff, then run B v2 three times (~10 min of console under the lock; no reset expected). Shows
whether P5's -22 ms/token is real and safe.")

Repo `/Volumes/NVM/AI Coding Projects/Tensor64`, `main`. **No console access: do not run anything on the SC64/N64, do not
take the SC64 lock.** Mac builds and host tests only. Shared checkout: commit with `git commit -- <paths>`, never `git add -A`.
Read first: `docs/research_notes/2026-10-20_w7_overlap_build_receipt_v1.md` (incl. the Review section),
`docs/research_notes/2026-10-20_w7_overlap_results_v1.md`, `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`.

## The failure (MEASURED-PHYS)

Session B3 (`/Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/captures/20261020-112149_b_s3/guest_usb.log`):
`ERROR,X5_STEP,step=decode_mismatch,case=p5_ring_irq,rep=0,id=-1,expected_id=1441,crc=011ffca6,expected_crc=5cd33d22,pass=127`.
B1 and B2 passed the same case bit-exactly (469.6 ms). id -1 = `e_step` returned an error during the timed decode step; the
real failing step was swallowed because `w7_log` only counts lines while `w7_in_window` is set (`w7_common.h:32`).

## Fixes (ROM B only; ROM A, its build dir and hashes stay untouched)

1. **Latch in-window errors.** While `w7_in_window`, the first `X5_STEP_FAIL` stores its fully formatted line (bounded static
   buffer, e.g. 256 B) plus a count; when the window closes (normal or fail path) print the latched line via `w7_log` before
   any other output, followed by a one-line chain/ring state dump (next_load, finalized, pending, pending_k, in_flight,
   isr_* counters, ring finished[] for all slots, PI_REG_STATUS). The success-path telemetry and its schema stay unchanged.
2. **Root-cause audit of P5 and fix every real race you find**, with a written argument per item in the receipt. Candidates
   from my reading (verify, do not assume):
   a. Main-thread mutation of state the PI ISR reads, with the ISR live and outside `p5_polling`: `ring_pass_start(&chain.ring,
      ...)` / `ring_retire_prev` (`w7b_main.c` ~359, `w7_ring_sched.h` ~30-45), `chain.stopped`, `chain_cache_finalize`, and
      any `stream`/`info[]` fields both sides write. Guard each mutation with a short critical section (libdragon
      `disable_interrupts()`/`enable_interrupts()`, no PI-busy spin inside it) or prove it safe.
   b. Pre-DMA D-cache maintenance for P5 slots: the polled ring does its pre-DMA maintenance in main; the ISR-issued DMA in
      `chain_hw_start` does none. If any line of a slot can be dirty when the ISR issues a DMA into it (e.g. `map_stream_layer`
      or anything writing into slot memory, or stale heap use), a later eviction overwrites the DMA'd bytes. Ensure every slot
      is written back/invalidated in main **before** it becomes issuable (i.e. at retire time), or show no write ever touches
      slot memory.
   c. An ISR that arrives while `p5_polling` is set is dropped (perf, not correctness): replace the flag with masking
      interrupts around the poll (the pending PI interrupt then fires after `enable_interrupts`), or argue why the flag is fine.
   d. Busy bits: ISR/poll check only `PI_STATUS_DMA_BUSY` while `chain_hw_start` aborts on `PI_STATUS_BUSY` (DMA|IO). Make the
      completion/issue decision consistent (treat IO-busy as busy in both; never abort for an IO-busy that a host AUX write can
      cause; bounded handling instead).
3. **Host check.** Extend the existing host tests (`benchmarks/n64/w7_overlap_v1/test_w7_sched.c` or a new host harness) with
   a randomized interleaving test: simulate ISR delivery at every main-thread instruction boundary you can model (at least at
   each statement between ring/chain mutations) over the full 128-token P5 load schedule and assert no slot is issued while
   in use and every load is finalized in order. It must FAIL on the v1 code if your root cause is right (say so either way).
4. **Runner:** `scripts/run_w7_overlap_v1_physical.py` on a guest `ERROR` line: do not raise immediately; keep reading until the
   guest's terminal SRAM save or the session budget, capture `capture/telemetry.sav` (bounded), write `telemetry.txt` and
   `strict.json` with `passed: false` and the errors, then exit non-zero. Guest CRASH handling stays as is. Add a test.
5. **Build** ROM B v2 into `/Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_b_v2/` with the existing builder
   (new build ID; same staged sc64aux/crash_recovery/hardware_telemetry byte-identity check; I-cache alias check
   `attention:lrintf`; RDRAM estimate). The control case `x5g3_ring_cr` and P4 must keep their arithmetic and expected token
   1441 / CRC `5cd33d22`. Record the zhash of the ROM.

## Deliver

Commits on `main` (pushed): source + tests + builder changes; receipt addendum "ROM B v2" in the build receipt with: root
cause verdict per candidate (a-d), the interleaving-test result on v1 and v2, the new ROM hash, exact HIL commands for B v2
x3 (`--build .../build_b_v2`), and anything not done. Run `.venv/bin/pytest -q experiments/t64_quality/test_w7_overlap_v1.py`
and the C host tests; report both result lines. Stop and report rather than guess if a fix needs console access.
