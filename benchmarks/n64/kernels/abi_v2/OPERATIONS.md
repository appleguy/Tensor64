# Packed numerical ABI v2 — host package 2.0.0

Import `benchmarks.n64.kernels.abi_v2` (`ABI_VERSION = 2`). This versions the
**host primitive contracts below**, including explicitly named experiments.
Full-model packed/RSP agreement and trained generation remain unaccepted.

All packed bytes are big-endian; C buffers use native types and caller-owned
capacities. Binary32 arithmetic uses nearest/ties-even, separate multiply/add,
and no fast-math. Checked C compositions require disjoint buffers; scratch may
change on failure. Python rejects invalid inputs with exceptions; most standalone
C operations return `0/-1`; `t64_*` statuses follow `../t64_kernels.h`.

| Operation / implementation | Inputs → outputs and numerical contract |
|---|---|
| `code_range`, `tile_scales_f32`, `pack_tiles*`, `unpack_tiles*` | Finite FP32 `[R,C]`, R%8=C%64=0; 3/4-bit codes, scale=max(absmax/qmax,1e-8). RNE codes, offset-8 nibbles. Tiles ordered column-group, row-block; BE words ordered four-column group, row; four nibbles run low to high. Append one BE FP16 or signed Q0.15 scale per tile. INT3 still uses nibbles. |
| Q0.15 serialization / `bridge_fp16_blob_to_q15` | **FP32 scale×32768 rounds directly, ties-even**; range 0..32767; zero only for zero-input tiles. Nonzero unrepresentable scales reject. Bridge intentionally rounds an already FP16-rounded scale: diagnostic compatibility only. |
| `q6_tile_accumulate`, `packed_bytes` | Signed integer dot×Q15 scale → floor(product/512) per group; byte estimator reports nibble storage plus scales (`dense3=True` is an estimate, no dense encoder). |
| `pack_rows_int4_fp16`, `unpack_rows_int4_fp16`, `pack_rows_strict` | FP32 `[N,64]` ↔ 34-byte rows: 32 low-nibble-first code bytes + BE FP16 scale. Row scale=max(absmax,1e-8)/7; zero row sentinel; nonzero scale underflow rejects. Strict wrapper additionally rejects erased nonzero rows. |
| `expand_rows` | 34-byte rows → 66-byte rows (64 signed codes + unchanged scale). Reject negative/nonfinite scales and nonzero codes with zero/subnormal scale. |
| `dequant_model_weights` | Supplied model parameters → dequantized tensor dictionary; pad columns to 64, decode, trim logical width; transpose stacked experts and low-rank heads explicitly. This adapter does not run a model. |
| `embedding_lookup_v2.lookup` / C `t64_embedding_lookup` | Predecoded uint32 FP32-bit table + token IDs → copied bit rows, preserving signed zero. `embedding_packed_v2.lookup` / C counterpart decode touched Q15 tiles to FP32 bits; validate the full touched tile. Graph callback returns fresh `hidden_bits` and `e0_bits`; tied input rejects. |
| `t64_quantize_act`, checked `t64_norm_quant` | FP32 vector → scale=max(absmax,1e-8)/8191, int16 codes=clamp(RNE(x×RN(1/scale)),±8191), int32 sums per 64; tail zero-filled. Fused norm first computes ascending FP32 sum(x²), inverse sqrt(mean+1e-6), then `(x×inverse)×gamma`. Checked variant rejects nonfinite/rounding-mode errors before publication. |
| `t64_rmsnorm`, `t64_rne_f32_to_i32`, `final_norm_binding_v2.bind` | Raw RMSNorm has caller-validated geometry; RNE helper requires finite int32-range input. Binding consumes `hidden_bits`/gamma bits and replaces hidden rows using a supplied checked library. Integer-sqrt norm substitutes the bit-based sqrt below. |
| Projection `scores`, `t64_gemv_i4_q6_*`, Q6 epilogue | `[R,C]` tiled codes, BE Q15 scales, int16 activation → checked int32 sum of per-group floors. R%8=0; scalar/width wrapper require C%4=0 and matching logical widths. Atomic/width wrappers publish from scratch only on success; base C may publish partial rows. FP32 epilogue=RN(RN(score)×RN(act_scale/64)); zero becomes +0. |
| `head_scalar_v2.head`, float-head `t64_head_stage_a/b`, `head_binding_v2.bind` | Complete 64-column groups; A materializes FP32, requantize before B. B selects lowest ID among equal **rounded FP32 logits**, identically with/without materialization. Overflow produces no valid token. Binding maps hidden→head_a_bits→logit_bits/token_ids. Q6-winner candidate and parent kernels remain comparison controls. |
| `route_top1(logits)`, PyTorch router adapter, `compare_routes` | Finite FP32 logits → **lowest expert ID on ties** and margin; adapter supports top_k=1 with configured softmax gate semantics. **ROUTE_MARGIN_EPSILON=0.01 is diagnostic only**; audit reports every flip and never forces routes. |
| `router_input_bits`, `router_q30_core`, `router_gate_bits`, Python `gate` | Experimental finite FP32 bits (C: 1..16 experts) → winner and Q30 gate/bits. Exact max-minus-logit → ties-even Q8.24, clamp at 16; approximate exp by ten rounded Q30 squarings of 1−delta/1024; normalize ties-even. Not host-libm softmax equivalence. |
| `sigmoid_q30_bits`, `sco340_sqrt_f32_bits` | Experimental FP32 bits → FP32 bits: sigmoid uses the two-logit Q30 gate (negative side uses complement); sqrt uses integer rounding, accepts nonnegative finite values and preserves ±0. Invalid bits leave output untouched. |
| `shifted`, `dispatch`, `combine`, `swiglu` / C scalar | Lookahead shifts each batch independently; dispatch assigns token-major, choice-major expert slots and drops over capacity. Combine rounds each slot×gate and ascending choice sum to FP32. SwiGLU rounds sigmoid, gate×sigmoid, then ×up; Python supplies sigmoid, C uses Q30 sigmoid. |
| `sco340_linear`, `residual_v2` | Linear: contiguous `[expert,token,K]` × `[expert,out,K]`, ascending-K FP32 product then sum. Residual: `x+(shared+routed)` with both additions rounded; checked C stages into scratch before publishing. |
| `attention`, `attention_host_c`, `AttentionCache` | Experimental host double GQA `[head,pos,channel]`; consecutive KV-head repetition, explicit absolute-position causal mask, max-subtracted exp, weighted sum then division. Cache commits append only after successful attention; positions strictly increase. No INT8-KV or console ABI claim. |
| `indices`, `engram_multipliers/address/context` | Orders 2/3, uint32 tokens < vocab, vocab as missing-history sentinel. SplitMix64-derived odd multipliers; wrapping uint32 token products, xor, >>15, multiply, xor >>13, modulus rows. Context uses most recent left history. |
| `engram_lookup/scale/values/seeded_values/concat` | Address → 34-byte row codes/raw FP16 bits → exact FP32 values. Scale decoder supports positive subnormals; zero scale requires zero codes. Seeded stage derives multipliers; concat emits `[token,512]`, order 2 then 3, four heads/order, 64 channels/head. Staged value/concat output survives checked errors. |
| `sco340_engram_gate`, `_q30`, `_integer` | Normalize x and key with supplied gamma/epsilon, ascending FP32 dot×scale→sigmoid, then `x+gate×value`. Base uses host sqrtf/expf; Q30 replaces sigmoid; integer replaces sqrt too. Caller supplies scratch; output/gate publish only after success. |
| `schedule`, `trace`, `forward_trace`, `forward_passes`, `execute` | Configuration → ordered group/loop/layer/router/KV/memory/head events; outer passes carry prior hidden lineage. Executor prevalidates callbacks `(state,step,identity)→state`; it supplies orchestration only. |

Run from the repository root (NumPy, CPU PyTorch and Apple Clang required):

```sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python -m unittest discover -s benchmarks/n64/kernels/abi_v2
```

`_build.py` puts all libraries and generated C in NVM temporary directories,
specializes for the executing CPU, and cleans them at test/process exit. Never
link all C variants together: norm and head alternatives intentionally share
symbols. Port scope and remaining acceptance work: [proof/PORTING_ARTIFACT.md](proof/PORTING_ARTIFACT.md).
