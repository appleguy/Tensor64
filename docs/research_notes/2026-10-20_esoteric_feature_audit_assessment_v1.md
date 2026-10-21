# Assessment: owner-uploaded "Esoteric-Feature Audit" vs Tensor64 evidence (2026-10-20, t64-codesign)

Source: owner upload ~5:3x PM PDT, verbatim in `2026-10-20_owner_upload_esoteric_feature_audit_v1.md` (ChatGPT deep
research; it read the README/status prose, not the research notes, and says its picks are unproven). Each row checks the
report's claim against what this repo already measured or built. Labels: MEASURED-PHYS / HOST / ANALYTIC.

| Report idea (its rating) | Tensor64 evidence | Verdict |
|---|---|---|
| LUV packed INT4 + 48-bit accumulator/VCO (High) | SOL7-A, `manual_sol_20261020/sol7_architecture_closeout.md`: MEASURED-PHYS correct (88/88 canary, 26/26 matrix) but whole-call -72.1% vs SOL5 on the body shapes; RSP-only bracket also slower | Done, measured loss; closed |
| VRCP/VRSQ RSP-resident RMSNorm/softmax (Med-High) | `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`: MEASURED-PHYS RSP fixed-point softmax 580.1 ms/token (softmax 118.9 ms), RSP activation fusion 638.8 ms/token vs 439.8 CPU path; loss = conversions, metadata, cache maintenance, dispatch around the call (a432d37 used restoring division, not VRCP, but the division was not the cost) | Done in substance, measured loss |
| VI blanking / scanout scheduling (Medium, maybe High) | `Tensor64-Private/working/vi_mode_ab_v2/batch.log`: MEASURED-PHYS SOL5 decode VI off 438.52, 320-wide +1.42 ms (+0.32%), 640-wide +4.36 ms (+0.99%, n=1) | Measured small; benchmark decoders already run VI off |
| CDE scratch lines + dirty discard (High) | `2026-10-19_code_placement_cache_workstream_v1.md` D1/D2: ANALYTIC 0.3-0.7 ms/token on `ff` + norm outputs; probe P3 planned | Planned; under 0.2% of a token |
| 64-bit LD/SD hot paths (Medium) | HOST: toolchain default `-mabi=o64 -march=vr4300` (mips64-elf-gcc -Q --help=target), so GCC already emits LD/SD for 64-bit data; hot CPU stages are FP32 + per-element `lrintf` (act/asoft), not copies | Low value; SOL8 attacks the real CPU cost |
| TLB cache colouring (Medium) | ANALYTIC: in unmapped KSEG0 the D-cache index is the physical address bits [12:4], so allocator/linker placement gives the same colouring with no TLB. The measured cache effect is I-cache layout (832-byte shift = +19.7 ms/token, `2026-10-20_sol6_gemv_ab_results_v1.md`), handled by the code-placement workstream | Not needed |
| Topology-aware RDRAM arena (Medium) | MEASURED-PHYS SP DMA x1.06 when PI lands in the same bank vs x1.04 on another device (`2026-10-20_rdram_physical_answers_v1.md`); SOL9 + SOL10 own bank placement | In progress (SOL9/SOL10) |
| SP DMA count/skip gather (High) | Unused in the decoder; weight streams are contiguous, so it fits only strided gathers (KV heads, scale sidebands). HW skip is 12 bits (note in `rsp/rsp_epilogue_b1.S:83`). SOL9 plan already lists strided count/skip DMA | Small; covered by SOL9 profiling |
| Adaptive per-class PI profiles (Medium) | PI already runs a qualified DOM1 5/5/15/1 profile; PI is not on the decode critical path today (0 weight bytes streamed in SOL5) | Revisit only for streamed families (SOL10) |
| RDP combiner as an elementwise engine (speculative) | Not tried. The 256-entry palette (TLUT) lookup is the more plausible angle than `(A-B)*C+D`, but it would pay the same conversion and handoff overhead that sank the RSP elementwise ports | Backlog, low priority |

## What carries over
The report's closing rule ("make the pieces cooperate without moving or converting the same bytes twice") matches the one
lesson behind the measured losses above: every RSP port of an elementwise stage was bolted onto an FP32 CPU decoder and paid
a float/fixed round trip each call. The untested version is a model whose numerical contract is fixed-point end to end
across a block (norm, softmax and activation in the RSP's Q formats, trained/QAT with that contract), so nothing converts
back to FP32 between stages. That is an architecture-pick question, not a kernel tweak: BACKLOG item for the co-design SIM
(needs per-stage RSP costs without the conversion terms, and a CPU/RSP balance check, since the RSP already carries ~246
ms/token of GEMV + head, and the W7 P6 overlap schedule already hid 38.6 ms/token of CPU work under it on its own ROM,
`2026-10-20_w7_overlap_results_v1.md`).
No new console work or thread is started from this report.
