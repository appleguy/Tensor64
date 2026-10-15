# SOL RSP scale epilogue and attention

## Summary

**Code, build and physical validation are complete.** The end-to-end decoder worker executed the unchanged resident-block ROM and captured strict-accepted SRAM. This report independently rechecked that saved evidence; no additional console reset or run was needed.

**MEASURED-PHYS:** the independent-KV block took **194.865 ms** for four passes, **48.716 ms per layer-pass**; the rank-128 factorized head took **22.880 ms**. The shared-storage control took **195.040 ms**, with a **22.770 ms** head. Accounted RDRAM high-water was **2,593,720 bytes**, excluding stack, in both controls. Native CPU-reference comparisons were bit-exact for the block and head; canaries and memory guards passed.

**ANALYTIC:** three resident layers at four passes plus the factorized head project to **607.475 ms/token, 1.646 tok/s**. At six/eight passes this becomes **899.772/1192.069 ms/token, 1.111/0.839 tok/s**. These extrapolate a synthetic fixture, rather than measure a complete trained decoder.

The RSP applies Q0.15 tile scales and accumulates full-width INT4 dots, including the head. Both attention products use the RSP; stable softmax remains on the CPU. **ANALYTIC:** maximum scale rounding error in the audited trained-G3 experts is **0.184%**; FP16 remains the exporter's default.

The microbenchmark's shared control reuses storage but refreshes current-token KV each pass. The queued models' frozen loop-zero KV semantics are implemented and physically validated in the subsequent end-to-end decoder; the distinction is explicit below. The optional PI-streamed FFN was not implemented. No GPU, WRX80 queue changes or Mac GLM restart were performed by this worker.

## Current cursor

- Native upstream/main guard passed through Moshi/Herdr. Direct tool-session HTTPS authentication remains unavailable; use the native visible-run wrapper for guard/build/physical/commit commands.
- Host exporter, strict-verifier, portable attention and fixed-scale block checks passed. Native RSP overlays fit DMEM and IMEM. The independent Luna ISA review found no must-fix issue; physical canaries remain decisive.
- Implementation checkpoint: `917f77c359f04ba5742ec0945e221083b01bad5b`. Uploaded artifact: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_build4/`; ROM SHA256 `0d42cd30de50f42f9ae843d3265c83520d8f3036b23c5a7fe8f1617bb3d2485a`, build identity `t64rom1:rb2e157a593aacd2ed39db9`.
- Accepted physical result: `run5_upload_run/`, captured by the decoder worker under the shared SC64 lock; completion `2026-10-14T21:23:22.577339+00:00`. The earlier passive listener timed out and released its lock; it is no longer waiting for Reset.
- Durable work evidence: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_20261014/`. Scale audit: sibling `sol3_scale_audit_20261014/scale_stats.json`.
- Final read-only recheck reproduced the saved strict report exactly, including both variants and all 126 stage rows (MEASURED-PHYS evidence). Saved recheck: `validation/final_strict_recheck_20261014T2340.json`.
- Next: principal integrates this report; subsequent optimization remains with the active decoder/kernel workstream. No additional console run is required for this report.

## Numerical contract (ANALYTIC)

Scale metadata is BE signed Q0.15, positive integer range 1–32767, with scale equal to the integer divided by 32768. Codes still use the original FP32 QAT scales; only serialized metadata changes. Underflow/overflow rejects export. `export_tile_bits_v1.py` adds `pack_tiles_q15`, `unpack_tiles_q15` and `--scale-format q15`; FP16 remains the byte-compatible default.

| ANALYTIC trained-G3 pack audit | Expert matrices | Tied embedding/head |
|---|---:|---:|
| Tile scales audited | 32,768 | 8,192 |
| Minimum scale | 0.00777817 | 0.02616882 |
| Maximum scale | 0.17138672 | 0.16992188 |
| Maximum relative Q0.15 rounding error | 0.18349% | 0.05831% |

All audited scales are finite, positive and representable. Q0.15 covers this distribution without a separate exponent. Private audit files are `sol3_scale_audit_20261014/{scale_stats,tied_head_scale_stats}.json`. This establishes metadata range, not trained quality for every future checkpoint or factorized head.

For each output row, the RSP computes the signed scalar dot D exactly, then stores `floor(D*S/512)` in Q6 units and sums these integers across K tiles. CPU reference arithmetic is independently signed scalar MAC plus signed floor division. The model initializer rejects an absolute accumulation bound above signed32 capacity. Relative to unrounded Q15-scale GEMV, the total tile-floor error is less than `tile_count * activation_scale / 64`, apart from final FP32 rounding. Scale rounding adds `activation_scale * sum(abs(dot) * abs(scale_error))`. These are arithmetic bounds, not a trained-model quality guarantee.

Attention uses GQA mapping `kv_head=query_head/4`, packed K position lanes, token-major V, dynamic per-query-head INT16 codes clipped at 8191, stable CPU exp/softmax, and dynamic nonnegative INT16 weight codes clipped at 32767. Per-token V scales are folded into the weights. Query-dot and V-sum errors are bounded by half the corresponding quantization step times the relevant sum of absolute codes. The same FP32 operation order is used in the CPU and RSP-product paths.

The CPU softmax split avoids introducing an unvalidated exp LUT while moving both large dot-product stages to the RSP. Its remaining cost is explicitly measured by the softmax counter; choosing a LUT later requires showing this counter still limits throughput. RMSNorm, RoPE, SwiGLU, residual additions and activation quantization remain on the CPU.

The independent control uses a separate KV history for each recurrent pass. The shared-storage control aliases one history and updates its current-token slot at every pass. **This differs from the queued model's frozen loop-zero reuse:** it does not skip later K/V projections. The follow-on `benchmarks/n64/e2e_decoder_v1/e2e_core.c` computes/stores K/V only when `r==0`; its separate saved `e2e_L30_v1/hw_run2/run_receipt.json` is `accepted_bit_exact`. That trained-decoder artifact covers the queued semantics; its timings must not be substituted into this synthetic factorized-head table. The microbenchmark retains the control's spare histories in both variants, so any memory saving from removing them is a projection rather than the measured high-water.

The scaled-GEMV overlay occupies IMEM 2128 bytes and DMEM 3248 bytes; the KV overlay occupies IMEM 2368 bytes and DMEM 3376 bytes. Both fit the respective 4096-byte memories. These are linker/source-derived ANALYTIC sizes, not physical timings. The ISA contract was checked against the private SGI RSP Programmer's Guide's VMULF, VMACF, VMADH, VSAR and vector carry definitions; the source remains in the private N64 reference corpus.

## Validation (ANALYTIC / host evidence)

Portable C checks cover the complete recurrent block and head, fixed-scale accumulation bounds, GQA packing, signed extrema, KV sharing and quantization error bounds. The exporter and strict SRAM integration suite passed 15 tests. The passive-listener boundary suite passed 4 additional tests, including multiple log lines in one pipe read, a split completion marker, partial-marker EOF and cancellation. These checks are host evidence only; they do not establish RSP arithmetic correctness on hardware.

The strict verifier requires the original CRC envelope, exact ROM/ELF/source identity, both variant declarations, ordered nonoverlapping stage intervals, operation counts, passing memory guards, bounded RDRAM accounting and exact block/head output CRCs. Untimed physical canaries independently compare projection output, all attention key dots, value dots and the final attention vector before any timed result can be accepted.

## Physical results

**Run by the end-to-end decoder worker, completed `2026-10-14T21:23:22.577339+00:00`, under the SC64 lock; evidence `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_20261014/run5_upload_run/`.** Unmodified build4 ROM was uploaded and run; passive completion, then strict SRAM verification: `accepted_strict_local_schema`. The physical receipt records successful upload/capture and no AUX/SRAM polling during execution. The read-only final recheck matched the saved strict report exactly.

Correction to an earlier handoff: the crash in `run4_postreset_capture` belonged to a subsequently uploaded Engram ROM, identified by its META/build identity and symbolized crash location; it is excluded from this ROM's results. The private capture preserves the diagnostic details. An earlier upload receipt cannot establish which guest later ran after another worker replaces the cartridge image.

ELF SHA256: `321b224b028011326e3425c38b1829892ab3d041bf5096d65f6bb81acad29355`. SRAM SHA256: `0dc41d987d0026f9a61f4db6f2a6b85b145a5d354f5fa592635a01203c3f8d6c`. ROM/source identity is pinned above and in the evidence manifest.

**MEASURED-PHYS:** raw CP0 Count is authoritative; display conversion uses nominal 46,875,000 ticks/s. No Count calibration was performed for this run. One timed sample per control follows warm-up. Weights are synthetic; geometry is one physical layer × four loops. Untimed RSP-vs-CPU canaries, block/head comparisons and memory guards passed. Differences between controls are not confidence intervals.

| MEASURED-PHYS total | Independent KV | Shared-storage control |
|---|---:|---:|
| Block ticks | 9,134,284 | 9,142,509 |
| Block ms, four passes | 194.865 | 195.040 |
| ms per layer-pass | 48.716 | 48.760 |
| Head ticks | 1,072,520 | 1,067,334 |
| Head ms | 22.880 | 22.770 |
| Accounted high-water, bytes | 2,593,720 | 2,593,720 |
| Minimum heap remaining, bytes | 5,794,888 | 5,794,888 |

High-water includes CPU reference state and spare histories, excludes stack, and does not measure a three-layer trained allocation. Native CPU comparisons were bit-exact for block 512/512 and head 8192/8192 outputs (MEASURED-PHYS). Independent block/head CRCs: `bf45bf9c`/`5181a489`; shared: `e7c982da`/`0aa58574`.

| MEASURED-PHYS stage, ms summed across four passes | Independent | Shared-storage |
|---|---:|---:|
| Attention RMSNorm | 0.927 | 0.910 |
| Q projection | 15.578 | 15.570 |
| K projection | 6.014 | 5.924 |
| V projection | 5.992 | 6.013 |
| RoPE | 0.795 | 0.794 |
| KV store | 2.399 | 2.415 |
| Attention, complete | 42.085 | 42.393 |
| O projection | 15.620 | 15.618 |
| Attention residual | 0.544 | 0.550 |
| FFN RMSNorm | 0.818 | 0.823 |
| Gate projection | 28.430 | 28.372 |
| Up projection | 28.446 | 28.534 |
| SwiGLU | 15.301 | 15.344 |
| Down projection | 28.354 | 28.233 |
| FFN residual | 0.637 | 0.628 |
| Head RMSNorm, once | 0.247 | 0.227 |
| Head rank projection, once | 1.486 | 1.494 |
| Head vocab projection, once | 20.933 | 20.836 |

Nested counters below are already included above; do not add them again.

| MEASURED-PHYS independent-control counter | ms |
|---|---:|
| Block linear RSP, including scale accumulation | 89.081 |
| Block activation quantization | 18.469 |
| Block linear cache maintenance | 0.512 |
| Block final CPU output conversion | 20.065 |
| Attention query quantization | 2.740 |
| Attention RSP q·K | 2.811 |
| Attention CPU softmax/weight quantization | 29.637 |
| Attention RSP ·V | 2.856 |
| Attention final conversion | 3.118 |
| Attention cache maintenance | 0.877 |
| Head RSP, including scales | 10.691 |
| Head CPU output conversion | 10.965 |

Against the previous probe's **MEASURED-PHYS** block 656.5 ms, CPU scale epilogue 389.5 ms, CPU attention 155.2 ms and head 62.0 ms, the **ANALYTIC** block speedup is approximately 3.37× and head speedup 2.71×. Numerical contracts differ, so this is a fixture performance comparison rather than an unchanged-output claim. The new linear RSP interval processes 8.913 million MACs at approximately 100.1 MMAC/s, including scales and dispatch/DMA overhead (ANALYTIC rate derived from measured counters).

RSP linear work is now the largest block component. CPU softmax/weight conversion dominates attention, while CPU final conversion remains substantial for the head. LUT softmax, epilogue/cache improvements and batching should be judged against those counters. This experiment does not isolate an RDRAM bandwidth ceiling.

## Resident scaling model (ANALYTIC)

For each accepted variant, let `B` be its measured whole-block time for one physical layer at four recurrent passes, and `H` its measured factorized-head time. Assuming identical per-pass cost for three resident layers and sufficient RDRAM, the projections are:

| ANALYTIC passes/layer | Independent ms/token | Independent tok/s | Shared-storage ms/token | Shared-storage tok/s |
|---|---:|---:|---:|---:|
| 4 | 607.475 | 1.646 | 607.890 | 1.645 |
| 6 | 899.772 | 1.111 | 900.451 | 1.111 |
| 8 | 1192.069 | 0.839 | 1193.011 | 0.838 |

For p passes, the formula is `3*p*B/4 + H` ms/token, with reciprocal `1000/(ms/token)` tok/s (ANALYTIC). This extrapolates the synthetic fixture at fixed context. It includes repeated K/V projections and cannot quantify the queued model's frozen-KV savings. It excludes PI-streamed weights, trained quality, changed cache behavior, the larger tied head and a separately verified three-layer allocation. The subsequent trained-decoder and kernel-library measurements supersede these projections for deployment decisions; see `2026-10-14_kernel_library_and_optimization_v1.md`. The optional streamed-FFN experiment has not been implemented.

## Coordinator handoff

No additional console Reset or run is required to finish this report. The earlier passive listener ended, and the successful saved run supersedes its pending handoff. The console may now contain another worker's ROM: do not reset it or rely on the old staged-upload receipt without freshly checking ownership and image identity. Garbled video alone does not identify completion or a crash. This worker has not restarted the Mac GLM run.

For an explicitly scheduled repeat, launch through the native Moshi visible-run wrapper with a fresh output directory. The runner holds the standard SC64 lock through upload, passive completion and strict capture:

```sh
python3 -u scripts/run_resident_rsp_block_v2_physical.py \
  --build /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_build4 \
  --output /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol3_resident_rsp_v2_20261014/NEXT_CREATE_ONLY_RUN \
  --timeout 120
```

If the active guest cannot honor AUX reboot, arrange a physical Reset only after the capture listener is ready. A timeout never authorizes automatic reset or SRAM scraping. The passive-reader follow-up handles burst/split log lines and cancellation.

The optional PWD=5 PI-streamed FFN remains unimplemented. Follow-on optimization belongs to the active decoder/kernel workstream; this report adds no competing console run, training job or queue edit. The requested `SOL3_DONE` marker points to the final report commit so the principal's existing resume rule discovers these results.

## Follow-up: frozen KV and remaining optimization value

The measured layer-pass average does **not** carry over unchanged. The decoder's `e_step` gates K/V projections, K RoPE and KV storage on `r==0` (`benchmarks/n64/e2e_decoder_v1/e2e_core.c`). Query projection, q·K, softmax and ·V still run on every pass. Frozen KV changes their values, but does not reduce their dense RSP operation counts at the same shape/context.

**ANALYTIC KV-only correction:** the probe spends 12.006 ms on K/V projections and 2.399 ms on KV storage across four passes. Skipping these in the later three passes saves 10.804 ms per four-pass layer, reducing the average from 48.716 to **46.015 ms**; later passes are approximately **45.115 ms**. Skipping K RoPE adds a small further saving. This is subtraction from measured stages, not a new physical result. It does not correct for the decoder's different norm/step-embedding code, cache behavior, exp implementation, head, or active context. The original 607.475 ms/token projection deliberately retained all repeated-KV work.

**MEASURED-PHYS decoder reference:** use the accepted `e2e_L30_opt5/hw_run1` run, 451.684 ms/token. Averaging all five equal-length decode runs gives core GEMV **262.810 ms**, tied-head backend **43.363 ms**, and softmax/weight conversion (`asoft`) **11.586 ms/token**. The short prompts plus generation exercise an average of **23.7 active positions** (ANALYTIC workload count); RSP K/V dot kernels still process their padded 128 slots. Some summary-note stage values came from individual prompts; these figures average all prompts.

| Opportunity | Present evidence / ANALYTIC limit | HYPOTHESIS, unmeasured saving |
|---|---|---|
| Fused fixed-point RSP score scaling, LUT softmax, normalization and weight conversion, current short contexts | `asoft` costs 11.586 ms/token; eliminating the entire stage cannot save more than that stage without also changing adjacent work | New stage cost 2–5 ms/token; net saving **6.6–9.6 ms/token** |
| Same softmax work at full 128-position context | Descriptive fit across the five prompts predicts about 50 ms/token for the present CPU stage; this extrapolates far beyond the observed context domain and has no held-out validation | New stage cost 8–15 ms/token; net saving **about 35–42 ms/token** |
| DMEM weight double buffering | Already implemented: asynchronous `GV_W0/GV_W1` prefetch. Batch dispatch plus in-DMEM accumulation is also present; opt4→opt5 observed total reduction **6.053 ms/token** (MEASURED-PHYS) | No additional gain should be credited merely for adding two buffers again |
| Further GEMV scheduling/unpack/dispatch optimization | Combined core+head interval 306.172 ms/token for 29.753 million MACs, about 97.2 effective MMAC/s (ANALYTIC rate) | If inclusive throughput reaches 105–120 MMAC/s, save **22.8–58.2 ms/token**; this is a target scenario, not evidence that double buffering alone can deliver it |

The softmax ranges are engineering budgets, not calibrated cycle predictions or confidence intervals. They assume fusion with the attention path, reusable DMEM scratch/LUT storage and block-floating scale metadata; scalar table gathers, normalization, dispatch and conversion costs still need measurement. Fixed-point softmax changes the current numerical contract and requires an independent reference, explicit error bounds and trained-logit/quality checks.

Both optimizations shorten the same serial token dependency path: GEMV → q·K → softmax → ·V → O projection → FFN → next pass. Current backend calls flush/wait before their consumers. Consequently distinct stage savings approximately add; moving softmax to the RSP does not make it concurrent with GEMV on that same RSP. DMEM ping-pong instead overlaps **SP DMA with arithmetic inside GEMV**. Any future CPU/RSP head pipeline would need a new schedule and should not reuse this additive estimate blindly.

Priority at the measured short contexts: improve the much larger GEMV/head interval first; fixed-point softmax has a larger payoff at full hot-KV context. Evidence and reproducible calculations: private `sol3_resident_rsp_v2_20261014/validation/followup_kv_softmax_gemv_20261015.json`, which pins the source strict-report hashes. This follow-up ran no GPU or console job.
