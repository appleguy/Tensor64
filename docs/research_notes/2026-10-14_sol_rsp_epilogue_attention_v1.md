# SOL RSP scale epilogue and attention

## Summary

**In progress: native build and host reference checks passed; physical validation is pending.** New create-only benchmark: `benchmarks/n64/resident_block_rsp_v2/`. The prior resident-block sources and ROM remain the comparison control.

The RSP now applies positive signed Q0.15 tile scales to full signed 32-bit INT4 dots and accumulates Q6 outputs across input tiles. VMULF/VMACF plus high-word products preserve the dot width; activation precision is unchanged. CPU work after each projection is one final conversion per output, including the factorized head. FP16 remains the exporter's default. **ANALYTIC, computed from the real trained-G3 pack:** expert scales span approximately 0.00778–0.17139, with maximum Q0.15 relative error approximately 0.184%; tied embedding/head scales span approximately 0.02617–0.16992, with maximum relative error approximately 0.059%.

Both attention products execute on the RSP using INT8 K/V and per-token scales. Stable FP32 softmax stays on the CPU and has separate counters. The numerical reference includes query and weight quantization, with host checks of their analytic error bounds. Independent-history and shared-loop-history variants are both implemented; neither is a trained-quality result.

The strict SRAM sibling binds ROM/ELF/source identity, payload CRC, terminal status, guard regions, interval ordering, both variants and bit-exact block/head comparisons. The physical runner holds the existing SC64 lock through upload, execution and capture. It listens for the guest's terminal USB save signal; it never polls AUX or SRAM during timed execution. A timeout does not trigger an automatic reset or SRAM scrape.

No GPU, WRX80 queue or Mac GLM restart was performed. The new N64 run is explicitly authorized by the current sub-goal.

## Current cursor

- Native upstream/main guard passed through Moshi/Herdr. Direct tool-session HTTPS authentication remains unavailable; use the native visible-run wrapper for guard/build/physical/commit commands.
- Host exporter, strict-verifier, portable attention and fixed-scale block checks passed. Native RSP overlays fit DMEM and IMEM. The independent Luna ISA review found no must-fix issue; physical canaries remain decisive.
- Implementation checkpoint: `917f77c359f04ba5742ec0945e221083b01bad5b`. Uploaded artifact: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_build4/`; ROM SHA256 `0d42cd30de50f42f9ae843d3265c83520d8f3036b23c5a7fe8f1617bb3d2485a`, build identity `t64rom1:rb2e157a593aacd2ed39db9`.
- Upload succeeded, but the existing guest ignored AUX halt/reboot. The first listener timed out without any SRAM scrape. A capture-only listener is now waiting for the owner's physical N64 Reset/power-on under the standard SC64 lock; no warm launch or measured result is claimed.
- Durable work evidence: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_20261014/`. Scale audit: sibling `sol3_scale_audit_20261014/scale_stats.json`.
- Next: complete the staged console launch, capture only after the guest's durable-save completion signal, strict-verify both variants, and compute resident-layer projections from accepted timings. Preserve failures; do not classify a failed numerical canary as accepted timing evidence.
- `SOL3_DONE` is intentionally absent until all mandatory deliverables and physical validation are complete.

## Numerical contract (ANALYTIC)

Scale metadata is BE signed Q0.15, positive integer range 1–32767, with scale equal to the integer divided by 32768. Codes still use the original FP32 QAT scales; only serialized metadata changes. Underflow/overflow rejects export. The real pack's scale quantization error and exporter parity tests are saved privately.

For each output row, the RSP computes the signed scalar dot D exactly, then stores `floor(D*S/512)` in Q6 units and sums these integers across K tiles. CPU reference arithmetic is independently signed scalar MAC plus signed floor division. The model initializer rejects an absolute accumulation bound above signed32 capacity. Relative to unrounded Q15-scale GEMV, the total tile-floor error is less than `tile_count * activation_scale / 64`, apart from final FP32 rounding. Scale rounding adds `activation_scale * sum(abs(dot) * abs(scale_error))`. These are arithmetic bounds, not a trained-model quality guarantee.

Attention uses GQA mapping `kv_head=query_head/4`, packed K position lanes, token-major V, dynamic per-query-head INT16 codes clipped at 8191, stable CPU exp/softmax, and dynamic nonnegative INT16 weight codes clipped at 32767. Per-token V scales are folded into the weights. Query-dot and V-sum errors are bounded by half the corresponding quantization step times the relevant sum of absolute codes. The same FP32 operation order is used in the CPU and RSP-product paths.

The CPU softmax split avoids introducing an unvalidated exp LUT while moving both large dot-product stages to the RSP. Its remaining cost is explicitly measured by the softmax counter; choosing a LUT later requires showing this counter still limits throughput. RMSNorm, RoPE, SwiGLU, residual additions and activation quantization remain on the CPU.

The independent control uses a separate KV history for each recurrent pass. The shared variant uses one logical history and updates its current-token slot at each pass, matching the queued models' shared-loop semantics. The benchmark retains the control's storage in both cases; any future memory saving from removing spare histories is a projection, not the measured high-water.

The scaled-GEMV overlay occupies IMEM 2128 bytes and DMEM 3248 bytes; the KV overlay occupies IMEM 2368 bytes and DMEM 3376 bytes. Both fit the respective 4096-byte memories. These are linker/source-derived ANALYTIC sizes, not physical timings. The ISA contract was checked against the private SGI RSP Programmer's Guide's VMULF, VMACF, VMADH, VSAR and vector carry definitions; the source remains in the private N64 reference corpus.

## Validation (ANALYTIC / host evidence)

Portable C checks cover the complete recurrent block and head, fixed-scale accumulation bounds, GQA packing, signed extrema, KV sharing and quantization error bounds. The exporter and strict SRAM integration suite passed 15 tests. The passive-listener boundary suite passed 4 additional tests, including multiple log lines in one pipe read, a split completion marker, partial-marker EOF and cancellation. These checks are host evidence only; they do not establish RSP arithmetic correctness on hardware.

The strict verifier requires the original CRC envelope, exact ROM/ELF/source identity, both variant declarations, ordered nonoverlapping stage intervals, operation counts, passing memory guards, bounded RDRAM accounting and exact block/head output CRCs. Untimed physical canaries independently compare projection output, all attention key dots, value dots and the final attention vector before any timed result can be accepted.

## Physical results

**Run by the e2e-decoder worker (Claude Opus 5.5), 2026-10-14 ~21:30 UTC, under the SC64 lock; evidence `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_20261014/run5_upload_run/`.** Unmodified build4 ROM (SHA256 `0d42cd30...485a`) was uploaded and run; passive completion, then strict SRAM verification: `accepted_strict_local_schema`.

Correction to an earlier handoff: the FPE crash capsule (epc 0x8001309c, FCR31 0x01820e04) seen in `run4_postreset_capture` was NOT this ROM. Its gp (0x80030988) matches Gemini's `engram_microbench.elf`, its META row names `t64rom1:engram01...`, and the epc symbolizes to `engram_dequantize_row` (engram_reference.c:188, a `mul.s` on an fp16-derived scale; denormal/invalid operand with FS=1 raises Unimplemented Operation). The engram upload had overwritten the staged Sol3 ROM. No change to Sol3 code was needed.

MEASURED-PHYS (guest CP0 Count at nominal 46.875 MHz; synthetic weights; one physical layer x 4 loops; untimed RSP-vs-CPU canaries passed; block and head outputs bit-exact vs the CPU fixed-contract reference in both variants; guards passed):

| Variant | Block (4 passes) | Factorized head (rank 128) | RDRAM accounted high-water |
|---|---|---|---|
| independent KV | 9,134,284 ticks = 194.9 ms | 1,072,520 ticks = 22.9 ms | 2.59 MB |
| shared KV | 9,142,509 ticks = 195.0 ms | 1,067,334 ticks = 22.8 ms | 2.59 MB |

Block breakdown (independent, ticks): linear RSP 4.18M, attention softmax (CPU) 1.39M, finish 0.15M, K/V RSP dots 0.13M each, activation quantization 0.87M, epilogue conversion 0.94M. ANALYTIC extrapolation with the table above (3 resident layers, not measured): 3*B + H = about 607 ms/token, 1.65 tok/s (4 passes/layer); this ignores the tied 8192x512 head (larger than the factorized head) and the CPU-softmax cost growth with context. The decoder worker's end-to-end ROM supersedes this for real-model numbers (`2026-10-14_e2e_decoder_L30_v1.md`).

## Resident scaling model (ANALYTIC)

For each accepted variant, let `B` be its measured whole-block time for one physical layer at four recurrent passes, and `H` its measured factorized-head time. Assuming identical per-pass cost for three resident layers and sufficient RDRAM, the projections are:

| Passes per physical layer (ANALYTIC) | ms/token (ANALYTIC) | tok/s (ANALYTIC) |
|---|---|---|
| 4 | `3*B + H` | `1000/(3*B + H)` |
| 6 | `4.5*B + H` | `1000/(4.5*B + H)` |
| 8 | `6*B + H` | `1000/(6*B + H)` |

Numeric values await strict-accepted physical measurements. This extrapolates the synthetic fixture; it does not include PI-streamed weights, trained-model quality, changed cache behavior, or a separately verified three-layer memory allocation. The optional streamed-FFN experiment has not been implemented.

## Coordinator handoff

The owner must physically Reset/power-on the N64 to launch the already uploaded ROM. This is a console action, unrelated to the Mac GLM job; this worker has not restarted that inference run. The current Moshi tab is **Tensor64 SOL3 staged ROM capture — Reset needed**, with evidence in `sol3_resident_rsp_v2_20261014/run2/`. A terminal timeout releases the lock without reset or SRAM capture. Before any later capture attempt, inspect that run's receipt and confirm the lock is free; never scrape a guest whose timed execution might still be active.

Capture-only recipe, using a fresh output directory each time:

```sh
python3 -u scripts/run_resident_rsp_block_v2_physical.py \
  --capture-staged \
  --staged-upload-receipt /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_20261014/run1/run_receipt.json \
  --build /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_build4 \
  --output /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_20261014/NEXT_CREATE_ONLY_RUN \
  --timeout 600
```

Launch the command through the native Moshi visible-run wrapper, then perform the physical Reset. The staged receipt binds the device and uploaded ROM hash; it does not itself establish that the ROM executed. The strict SRAM sibling supplies the numerical/identity gate after durable completion. No accepted per-stage measurements or token-rate projection exists yet.
