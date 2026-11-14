# G3 per-token numerics inventory

8,975 partial Tick events / token; 68 op/source groups; 8,414 service events; graph complete: false.
Counts are modeled Tick event blocks, not primitive executed instructions. Price totals below are service-demand sums, not token latency; the graph is incomplete and events overlap.

## Tick price coverage

| View | Priced events | Unknown service events | Sum priced cp0 ticks (not wall time) | Provenance/scope |
|---|---:|---:|---:|---|
| Default Tick catalog | 21 | 8,393 | 33,496,691 | MEASURED-PHYS-derived; only unconditional catalog rows |
| Conditional calibrated profiles | 3,581 | 4,833 | 38,240,731 | MEASURED-PHYS-derived; explicit profiles in JSON |

## Top 10 priced operation classes (conditional profile)

| Rank | Op | Unit | Tick events/token | Priced events | Priced cp0 ticks | Provenance |
|---:|---|---|---:|---:|---:|---|
| 1 | pi_weight | DMA | 20 | 20 | 33,196,740 | MEASURED-PHYS |
| 2 | norm_quant | CPU | 41 | 40 | 2,259,520 | MEASURED-PHYS |
| 3 | activation_quant | CPU | 80 | 40 | 1,253,920 | MEASURED-PHYS |
| 4 | tile_epilogue | CPU | 880 | 880 | 495,440 | MEASURED-PHYS |
| 5 | unpack_dots | CPU | 583 | 480 | 491,520 | MEASURED-PHYS |
| 6 | sampler | CPU | 1 | 1 | 299,951 | MEASURED-PHYS |
| 7 | cache_invalidate | CPU | 1234 | 1,080 | 209,480 | MEASURED-PHYS |
| 8 | cache_writeback | CPU | 486 | 160 | 29,760 | MEASURED-PHYS |
| 9 | tile_counter_publish | RSP | 880 | 880 | 4,400 | MEASURED-PHYS |
| 10 | UNKNOWN — no tenth priced operation class | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |

Only nine operation classes have prices in the explicit profile; rank 10 is UNKNOWN. Conditional service prices are not summed as exclusive wall time.

## Float32 classes and fixed-point alternatives

| Float32 class | Tick event counts/token | Candidate fixed-point path | Candidate cost / final.pt evidence |
|---|---|---|---|
| int4_code * Q15_scale -> f32 activation | cpu=1 (events, not primitive ops) | Keep the packed signed int4 code and Q15 scale; carry the scale into integer consumers or materialize a documented Q-format with s32 products. | UNKNOWN; NEXT_STEP |
| f32 sum-square, mean/epsilon, sqrt/reciprocal, gain multiply | norm_quant=41, trained_router=1 (events, not primitive ops) | Per-row power-of-two scale; signed 11-bit codes; s32 sum of squares; integer square root/reciprocal; explicit s64 epsilon correction. | UNKNOWN; EMPIRICAL_AND_CONDITIONAL_BOUND; max error 0.014155433 |
| s32 Q6 dot * f32 activation scale -> f32 | q6_to_float=100, tile_epilogue=880 (events, not primitive ops) | s32 dot * unsigned Q0.31 scale -> signed Q16.16 with s64 product, nearest-ties-away rounding and overflow rejection. | UNKNOWN; EMPIRICAL_AND_FORMAL_CONDITIONAL |
| f32 complex rotation: multiply/add/sub using sin/cos tables | rope=20 (events, not primitive ops) | Q1.15 sin/cos table and signed Q-format activation products accumulated in s32/s64 with explicit rounded shift. | UNKNOWN; NEXT_STEP |
| f32 max/scale, reciprocal/multiply, round-to-int8 K/V cache | kv_store=10 (events, not primitive ops) | Keep existing symmetric int8 K/V codes and per-head scale; compute/update scale and code conversion with a fixed-point max/reciprocal contract. | UNKNOWN; NEXT_STEP |
| f32 score scaling, max subtraction, exp, sum, reciprocal/divide and probability quantization | attention_finish=20, ordered_softmax_quant=160 (events, not primitive ops) | Q8.8 scores; Q0.24 exp(-delta) lookup/interpolation; u32 accumulation and Q16.16 normalized probabilities. | UNKNOWN; EMPIRICAL_AND_CONDITIONAL_BOUND; max probability error 0.000937522 |
| f32 probability * f32 value scale/value and per-head accumulation | attention_finish=20 (events, not primitive ops) | Quantized probabilities and int8 V codes with per-head scales; s32/s64 weighted accumulation followed by explicit requantization. | UNKNOWN; NEXT_STEP |
| f32 absmax/scale, reciprocal/multiply, round-to-s16 and group sums | activation_quant=80, norm_quant=41 (events, not primitive ops) | Explicit fixed scale and integer RNE/clamp to signed 16-bit codes; checked s32 group sums; preserve scale in a fixed Q format. | UNKNOWN; NEXT_STEP |
| f32 exp, reciprocal/divide and gate*up multiplication | cpu=40 (events, not primitive ops) | Pinned sigmoid/SiLU LUT in a documented Q format, integer gate*up product and rounded requantization; include LUT domain/saturation policy. | UNKNOWN; NEXT_STEP |
| f32 residual and routed-residual additions | engram_apply=1, residual_add=20, routed_residual_add=20 (events, not primitive ops) | Scale-aligned signed integer add in s32 with checked overflow and a declared rounding/renormalization boundary. | UNKNOWN; NEXT_STEP |
| f32 RMS normalization, router dot/accumulation, softmax exp and gate | route_publish=1, router_input=1, trained_router=1 (events, not primitive ops) | Q8.8 router logits; Q0.24 exp lookup/interpolation; u32 denominator and Q16.16 gate. Keep a CPU float argmax/unique check if route identity is required. | UNKNOWN; EMPIRICAL_AND_CONDITIONAL_BOUND; max gate error 0.000775874 |
| f32 row decode, RMS normalize, dot/gate, sigmoid and value update | cache_invalidate=1, cache_writeback=2, cpu=1, engram_apply=1, fence=2, rsp_command_opaque=1, rsp_submit=1, unpack_dots=1 (events, not primitive ops) | Integer row scales and RMS normalization, fixed-point dot/scale and LUT sigmoid, then scale-aligned integer residual update. | UNKNOWN; NEXT_STEP |

## Refreshed evidence by float class

- **input-row-decode** (unknown): No matched whole-kernel measurement; measure actual decode sizes/scales and downstream error. Sources: benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:g3_input_decode.
- **rmsnorm** (conditional): Warm whole norm_quant fit: 256/1024 training, 512/768 and second run held out; max 1526.5 Count ticks. Router RMS is not separately priced. Sources: benchmarks/n64/kernels/norm_quant.c:t64_norm_quant, benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:g3_trained_route.
- **q6-epilogue** (measured-window): epilogue_cost.py:price: warm 128 elements x 64, one dot pattern, Q31 scales 1259513/2097152/3212391, precomputed only. Fixed and fixed-to-float slower than float in every paired sample; float-scale conversion, other sizes/scales and complete ABI through 16384 unpriced. Sources: benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:g3_tile_epilogue, benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:g3_rank_head, benchmarks/n64/heldout_x5_v6/x5v6_main.c:rsp_gemv.
- **rope** (unknown): No matched whole-kernel cost; measure actual context positions, sizes and numerical error. Sources: benchmarks/n64/kernels/rope.c:t64_rope.
- **kv-scale-quantize** (unknown): No isolated full KV quantization price; measure head sizes/scales and long-context error. Sources: benchmarks/n64/kernels/kv_store.c:t64_kv_store_ctx.
- **attention-score-softmax** (conditional): Whole attention service is not a softmax primitive cost; short final.pt softmax bound only through 8 keys; measure 16384-key behavior. Sources: benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:g3_attention_pipeline.
- **attention-value-weighting** (unknown): Softmax-only evidence excludes value aggregation; measure full attention and cache/domain effects. Sources: benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:g3_attention_pipeline.
- **activation-quantize** (conditional): Warm whole activation_quant fit: 256/1024 training, 512/768 and second run held out; max 1253 Count ticks; actual boundaries/scales require validation. Sources: benchmarks/n64/kernels/norm_quant.c:t64_quantize_act.
- **swiglu** (conditional): Warm whole swiglu fit: 256/1024 training, 512/768 and second run held out; max 325.6667 Count ticks; fixed LUT and larger sizes unpriced. Sources: benchmarks/n64/kernels/swiglu.c:t64_swiglu, benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:g3_ffn_overlap.
- **residual-add** (conditional): Warm whole residual_add fit: 256/1024 training, 512/768 and second run held out; max 1358.8334 Count ticks; routed/engram variants unpriced. Sources: benchmarks/n64/kernels/swiglu.c:t64_vec_add, benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:g3_ffn_overlap.
- **trained-router** (conditional): final.pt gate experiment covers up to 10 logits; full router and route-preserving execution price unknown. Sources: benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:g3_trained_route.
- **engram** (unknown): No complete real-Engram numeric service or candidate error; measure actual row sizes/scales and token effects. Sources: benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h:engram_real.

## Measured mechanisms (not new Tick prices)

- **cpu-stream** (measured-conditional): codesign/tick_e2e/cpu_numerics_stream.py:cycles_per_element; cpu_numerics_stream_calibration.json:cases; missing: conversions, denormals, exceptions, real operand distribution and dynamic counts; no held-out fit.
- **coord-memory** (measured-conditional): codesign/tick_e2e/coord_memory.py:cycles; coord_memory_calibration.json:handshake,memory; missing: production queue/wait boundary, contention and held-out G3 validation.
- **rsp-stream** (measured-conditional): codesign/tick_e2e/rsp_numerics_stream.py:cycles_per_element; rsp_numerics_stream_calibration.json:cases; missing: other instructions, legal pairing, actual G3 instruction counts; independent conformance and held-out validation.
- **cache-invalidate** (measured-conditional): codesign/tick_e2e/cache_invalidate_primitive_calibration.json:domain,heldout; missing: dirty neighbors, wrapper, ISR and concurrency.
- **sp-dma** (measured-conditional): codesign/tick_e2e/sp_dma_count_spin.py:estimate_count; sp_dma_count_spin_calibration.json:directions; g3_sp_dma_geometry_calibration.json:occupancy; missing: fit residual is not held-out error; internal graph edges and exclusive occupancy remain unknown.
- **whole-numerics** (measured-conditional): codesign/tick_e2e/cpu_whole_numerics_calibration.json:cases; missing: cold, actual data, other sizes and fixed alternatives.
- **epilogue-window** (measured-window): codesign/tick_e2e/epilogue_cost.py:price; epilogue_cost_calibration.json:scope,windows; missing: other shapes/scales; float to Q31 conversion; complete current-scale ABI and 16384-element extrapolation; held-out validation.

## Console probe feed

See `console_probes.md` / JSON `unknown_probe_list`; it is scoped to the child console-microbenchmark lane. TMEM scratch and RDP compute are not relevant to this G3 path.

## Tick graph omissions

- GEMV and attention internal SP DMA and shared scratch ownership
- expert queued-command internal SP DMA
- cross-token ring ownership and scheduling
- optional UI and tokenizer execution

See `inventory.json` for per-source operation groups, per-event price provenance, documented CPU/FPU/RSP reference costs, source hashes and all error scopes.
