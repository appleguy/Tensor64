# Tensor64: MoE32 routing, INT4 QAT and N64 physical gates

**October 13, 2026.** Native WRX80 CUDA only for new training. Owner policy: no authored Ultra persona and no programming-language training. This increment executed read-only CPU studies and regression tests because GPU free memory was only **3499MiB**, below strict **16384MiB** admission. Both conservative/refined English/facts source/manifest SHA checks passed again. Windows llama-swap inference and Mac Colibri were not stopped.

## MoE routing capacity stress with actual dispatch parity

Files:
- `experiments/t64_quality/moe_routing_diagnostics_v1.py`
- `experiments/t64_quality/test_moe_routing_diagnostics_v1.py`
- `experiments/t64_quality/audit_moe_physical_overlap_gate_v1.py`
- `docs/research_notes/2026-10-13_moe_router_and_physical_overlap_gates_v1.json`

Probe uses reproducible synthetic Gaussian router logits, not a trained checkpoint. Verified that the predicted expert-overflow counts match the **actual `StreamedExpertPool` tensor dispatcher** for an explicit unbalanced test. At a token batch of 8192, **32 experts, Top-2, capacity factor 1.5**:
- balanced router: **0.0%** dropped, expert-load CV **0.041**
- moderate synthetic skew: **8.70%** dropped, expert-load CV **0.619**
- severe skew: **42.77%** dropped, expert-load CV **2.371**

These do **not** establish that trained MoE32 will collapse: no trained router or real corpus batches were examined. A deployment pilot must log observed counts, per-expert capacity overflow and drop rates, route entropy, expert load CV, Top1/Top2 quality, use of per-layer routing vs per-step, and on-cartridge temporal expert-cache reuse. Per-layer Top2 reduces predicted expert reads from 24 to 8 per decoded token on 2-group×2-physical-layer×3-pass architecture. Routing selected at loop0 and reused across deeper recurrent steps is an intelligence-versus-bandwidth tradeoff, not a free improvement. Without load balancing, larger expert count can lose training tokens even when ideal PI bytes/token improves.

## Verified physical PI rate and optimistic concurrency calculations

The source acceptance capture `2026-10-12_physical_g3_pi_rsp_compute_overlap_v1.json` recorded 8,454,144 bytes over 33,084,302 N64 Count ticks at 46,875,000 ticks/s, **11.978128 MB/s** with real RSP Q16 compute in a **separate 16KiB DMA** concurrency test. Its median concurrent/serial wall-clock ratio was ~**0.527** for 16KiB PI plus 1024 Q16 vector transforms. **Not full INT4**: it cannot be extrapolated directly to a complete decoder. The separate G3 full 8.45MB streaming acceptance confirms two distinct synthetic group transfers with 256-token hot KV allocation, not full model decode.

The hardware-informed analytical model explicitly uses physical PI rate and a hypothetical CPU/RSP per-layer kernel time. At **1.5 tok/s**, these lead to strong *negative* admission evidence for current kernels even under perfect overlap:
- G8 dense FFN1792: PI ~750ms/token, modeled compute path ~837ms, impossible to hit 667ms/token without changing transfer or compute.
- G11 dense FFN1792: PI ~1037ms, modeled compute ~839ms, impossible.
- Asymmetric 18-step FFN1408: PI ~651ms, modeled compute ~1158ms, needs substantial CPU/RSP improvement.
- 59.6M-parameter MoE32 Top2 E256: PI **518ms**, modeled compute **712ms**, misses 667ms target even under perfect overlap. Needs at least 45.6ms compute reduction before overlap overhead.
- Fine 34.4M MoE32 Top2 E128: PI **452ms**, modeled compute **677ms**, only ~9.9ms above the optimistic 667ms deadline. Needs **~0.83ms per effective layer** shaved from 12-step compute, *then* near-ideal PI/RSP overlap.

All times are **model estimates** except archived standalone PI timings. Expert random-fetch overhead and full RDRAM high-water are not included. A stronger existing archived real INT4 full-group physical capture, including explicit `rspq_flush()`, should be assessed separately before any new ROM is deployed; a new kernel capture must not preempt unrelated N64 agents.

## Weight INT4 error and causal frozen-checkpoint ablation

Files:
- `experiments/t64_quality/audit_G11_qat_weight_error_v1.py`
- `docs/research_notes/2026-10-13_G11_SFT_int4_weight_error_v1.json`
- `experiments/t64_quality/audit_qat_head_causal_v1.py`
- `experiments/t64_quality/test_qat_head_causal_v1.py`
- `docs/research_notes/2026-10-13_G11_head_INT4_causal_ablation_v1.json`

Read-only CPU evaluation of old **SHA-verified G11 80k** and **persona-free SFT2000** using exactly the same 32×128-token clean v4 assistant-validation contexts (3,919 supervised targets). No training and no inference/checkpoint changes.

| Model | Fully FP master NLL | Only tied head INT4 | Only attention/FFN core INT4 | All INT4 |
| --- | ---: | ---: | ---: | ---: |
| G11 80k | 3.016332 | 3.052237 | 3.098115 | 3.135311 |
| SFT v8 2000 | 2.446471 | 2.478406 | 2.493647 | 2.494322 |

For G11, tied 8K input/output head INT4 alone costs **+0.0359**, quantized core alone **+0.0818**. Full INT4 costs **+0.1190**. For SFT, tied head alone costs +0.0319, core alone +0.0472 and full cost +0.0479; interactions are nonlinear, do not add effects naïvely.

Head relative weight-MSE is larger (**7.33% G11**) than attention (**2.84%**) or FFN (**2.75%**), but the causal *loss* penalty of quantizing attention/FFN is greater in G11. Thus do **not** automatically promote costly FP16/INT8 vocabulary head as the default: it would consume much more PI bandwidth on every generated token. Prioritize more/better QAT, core calibration and eventually native INT8 KV/INT16 activation rounding. Test same training tokens, same corpus, same QAT 50%-vs-25%-last phase and output-first evaluation. These are small, clean-exact-document-disjoint heldout examples, **not** semantic-near-dup certified.

## Deployment gates and next actions

1. Native Windows RTX 4090 CUDA **must have >=16384MiB available** and no competing trainer; E: protected >=40GiB, T: >=13GiB for each create-only first-stage run. Do not terminate inference.
2. Once admitted: matched conservative/refined 48-step canaries, assess **128 generated-token** factual/instruction samples and locked eval before scheduling 2000/20000 or larger architecture pilots.
3. A new MoE32 Top2 pilot on pinned **English/facts, code-free, persona-free** corpus should log actual expert counts/dropped fractions at each layer and variance across domains. Compare E128 versus E256; test QAT 50% versus25%. Do not infer trained routing from synthetic normal logits.
4. Progress physical N64 with **production RSP INT4 GEMV, correct rspq flush**, paired PI-only/int4-only/combined captures, explicit 256-token KV plus tiled full runtime memory high-water, and native full token generation, all with strict SRAM/ROM/SummerCart provenance and exclusive console access.
