# SOL RSP scale epilogue and attention

## Summary

**In progress: native build and host reference checks passed; physical validation is pending.** New create-only benchmark: `benchmarks/n64/resident_block_rsp_v2/`. The prior resident-block sources and ROM remain the comparison control.

The RSP now applies positive signed Q0.15 tile scales to full signed 32-bit INT4 dots and accumulates Q6 outputs across input tiles. VMULF/VMACF plus high-word products preserve the dot width; activation precision is unchanged. CPU work after each projection is one final conversion per output, including the factorized head. FP16 remains the exporter's default. **ANALYTIC, computed from the real trained-G3 pack:** scale range is approximately 0.00778–0.17139; Q0.15's maximum relative scale error is approximately 0.184%.

Both attention products execute on the RSP using INT8 K/V and per-token scales. Stable FP32 softmax stays on the CPU and has separate counters. The numerical reference includes query and weight quantization, with host checks of their analytic error bounds. Independent-history and shared-loop-history variants are both implemented; neither is a trained-quality result.

The strict SRAM sibling binds ROM/ELF/source identity, payload CRC, terminal status, guard regions, interval ordering, both variants and bit-exact block/head comparisons. The physical runner holds the existing SC64 lock through upload, execution and capture. It listens for the guest's terminal USB save signal; it never polls AUX or SRAM during timed execution. A timeout does not trigger an automatic reset or SRAM scrape.

No GPU, WRX80 queue or Mac GLM restart was performed. The new N64 run is explicitly authorized by the current sub-goal.

## Current cursor

- Native upstream/main guard passed through Moshi/Herdr. Direct tool-session HTTPS authentication remains unavailable; use the native visible-run wrapper for guard/build/physical/commit commands.
- Host exporter, strict-verifier, portable attention and fixed-scale block checks passed. Native RSP overlays fit DMEM and IMEM. A bounded independent Luna ISA review is pending.
- Current build-only artifact: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_build3/`. Source changed afterward only to add a startup logger-attachment delay; rebuild before any upload.
- Durable work evidence: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_20261014/`. Scale audit: sibling `sol3_scale_audit_20261014/scale_stats.json`.
- Next: complete the ISA review, commit only owned paths, create a fresh build, execute one guarded physical run and strict-verify it. Preserve failures; do not classify a failed numerical canary as accepted timing evidence.
- `SOL3_DONE` is intentionally absent until all mandatory deliverables and physical validation are complete.

## Numerical contract (ANALYTIC)

Scale metadata is BE signed Q0.15, positive integer range 1–32767, with scale equal to the integer divided by 32768. Codes still use the original FP32 QAT scales; only serialized metadata changes. Underflow/overflow rejects export. The real pack's scale quantization error and exporter parity tests are saved privately.

For each output row, the RSP computes the signed scalar dot D exactly, then stores `floor(D*S/512)` in Q6 units and sums these integers across K tiles. CPU reference arithmetic is independently signed scalar MAC plus signed floor division. The model initializer rejects an absolute accumulation bound above signed32 capacity. Relative to unrounded Q15-scale GEMV, the total tile-floor error is less than `tile_count * activation_scale / 64`, apart from final FP32 rounding. Scale rounding adds `activation_scale * sum(abs(dot) * abs(scale_error))`. These are arithmetic bounds, not a trained-model quality guarantee.

Attention uses GQA mapping `kv_head=query_head/4`, packed K position lanes, token-major V, dynamic per-query-head INT16 codes clipped at 8191, stable CPU exp/softmax, and dynamic nonnegative INT16 weight codes clipped at 32767. Per-token V scales are folded into the weights. Query-dot and V-sum errors are bounded by half the corresponding quantization step times the relevant sum of absolute codes. The same FP32 operation order is used in the CPU and RSP-product paths.

## Physical results

Pending. Do not infer MEASURED-PHYS latency from the native build or host tests. The prior baseline is `2026-10-14_resident_block_physical_v1.md`; source-level and arithmetic claims above are ANALYTIC.
