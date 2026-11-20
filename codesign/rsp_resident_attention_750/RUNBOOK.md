# RSP-resident attention head: hardware-seat ABBA runbook (NOT EXECUTED)

**Status, 2026-11-12:** The opt-in source compiles, but **do not upload/flash** this experimental ROM yet. The on-device RSP arithmetic has not passed an Ares 128/128 byte-exact comparison against the new C reference. The ROMs under `variants/*/build` are host/unclean build fixtures using staged SD resources, not validated physical release candidates. No console, SC64, WRX80, or model server was touched by this lane.

## Gating prerequisites, in order

1. Have the host/emulation seat validate the independently built RSP `Head_Run` and `Softmax_Run` against `g3_fixed_attention.h` across **all 128 T75 rows**, including intermediate K dot packs, Q4 scores, Q15 exp, `sum_exp_q15`, `maxp`, chosen shift, WCode[256], final ValueDots, and final token CRC. Disallow passing on token IDs alone. The fixed C reference deliberately **changes** the FP32 CRC even though 128/128 token IDs match; the new target is `codesign/rsp_resident_attention_750/fixed-t75.txt`. Ares may require a non-focus-stealing emulator adapter. Do not launch the normal Ares GUI on a shared desktop without observing the M2 focus rule.
2. Resolve the default-off **ROM-byte-identity** gate. The off staged **source bytes** matched the frozen source, but a new off ROM built in a different path had a **different SHA-256** from the baseline ROM. Rebuild both candidates in the same controlled source/build directory and compare `cmp` and `shasum -a 256`; capture toolchain hash, link paths, build IDs. This is *not* an established byte-identical ROM yet.
3. Build truly physical sustained G3 release ROMs with current verified SD-extents, trained SFT-A bank, appropriate physical `--g3-physical --g3-sustained --g3-t75` contract; preserve 16K vocab, 256 context, G5L2, X5V6_F=704, expert640, PI fast DOM1 `(5,4,15,0)`, 4KiB text pad, disabled non-brief features, and 255 guard. Ensure at least one artifact for A default-off and separate B1 softmax-only and B2 fused-head. The present staged `build_variants.py` is for compile/host experiments, **not** the release-flash path.
4. The check for rung C (RSP norm + activation quant) must remain blocked: it has no numeric contract, no IMEM/DMEM fit, and no quality or timing evidence. Do not label any C measurement.

## ABBA design, one console lease only

Only after the gates above pass, use the console seat's established release/session controls. Capture artifact SHA-256, exact G3 geometry, source commit, manifest, bank SHA-256, T75 reference SHA-256, SD health, guard status, build ID, and first/last timer telemetry for each run. Preserve the current physical baseline `783.774520 ms/token`; reproduce A in the same session.

For each rung independently (A→B1, then A→B2, not both variants in one arm), run four **physical** captures in this exact order: **A1, B1, B2, A2**. Each cell must produce 128/128 correct token IDs and pass the **appropriate numeric CRC** (FP32 CRC for A; new C/RSP CRC for the experimental candidate); measure the same fixed 128 T75 decode slots. Keep PI timing and SD bank fixed. Accept a gain only if the median-of-two B time improves on the median-of-two A time, the ABBA drift bracket is flat enough for meaningful comparison, and neither candidate regresses model quality beyond the predeclared heldout CE tolerance. Record difference in ms/token with raw telemetry and measurement uncertainty; don't infer wins from queue counts.

Collect separately per head: K submit/wait, CPU softmax (A), CPU gain/VS packing (B), RSP fixed softmax body, RSP K→V chained body, SP DMAs and queue fences, V unpack/scale, attention residual; at token granularity measure CPU cycles with **no GEMV in flight** alongside RSP and PI occupancy. In previous data the post-Q gap was 107.5 ms/token, but this is **not** a measured CPU softmax span. Preserve the previous physical comparison 640→320 command count saved only 0.447 ms/token.

Stop immediately (fail-closed) on any guard fault, bad SD extent, stale/out-of-range scale, incorrect packed intermediate, unexpected ROM SHA, IMEM/DMEM overflow, non-matching numeric CRC, timeout, hang, or unexpected UI/display contention. Never write the physical bank as part of this probe.

## Exact host-side verification commands

Run from `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
P=codesign/rsp_resident_attention_750
cc -O2 -std=c11 -Wall -Wextra -pedantic "$P/test_fixed_attention.c" -lm -o /Volumes/NVM/AI_Agent_Runtime/tmp/g3_fixed_attention_test
/Volumes/NVM/AI_Agent_Runtime/tmp/g3_fixed_attention_test
# Existing host T75 C audit and new C numeric replay:
python3 "$P/run_host_eval.py" --fixed-only
cmp "$P/fixed-t75.txt" "$P/variants/fused-shift-v3/host-t75.txt"
# Compile current opt-in head using a fresh output name:
python3 "$P/build_variants.py" --mode fused --out "$P/variants/fused-from-runbook" --build-rom
/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-size "$P/variants/fused-from-runbook/build/obj/rsp_attention_kv.elf"
# Tick diagnostic, not a measured console result:
python3 "$P/tick_ladder.py"
# PyTorch heldout checkpoint eval:
PYTHONPATH="$PWD" OMP_NUM_THREADS=4 /Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python3 "$P/eval_checkpoint_quality.py" --examples 4 --max-tokens 128 --threads 4
```

The host C replay should have 128 T75 token IDs matching the SFT-A expected sequence and 0/128 full-line matches against FP32 CRC, by design. **RSP-versus-C byte-exact emulation is still a separate unsatisfied acceptance gate.**

## Predicted outcome and stop criterion

See `tick-ladder.json` for calibrated SP-DMA bracket, static lower-bound instruction model, and uncertainty. In this first scalar-VU prototype, 160 heads/token cost at least approximately **75.05 ms/token in new instruction bodies alone** (a single-cycle lower bound; no stalls). Even if all the 107.5ms post-Q gap could be removed, the scenario's optimistic lower end is approximately **751.24 ms/token** for fused B. Hence a run below 750ms/token is **not justified by the present model**. Prefer a vector-batched exp/scale implementation and a measured tagged CPU softmax span before the hardware ABBA.
