# Packed numerical ABI v2 — 2.0.0 (HOST)

Import `benchmarks.n64.kernels.abi_v2`; `ABI_VERSION=2`. This package versions
host primitives. Complete packed/RSP graph and trained-generation acceptance
remain open. [OPERATIONS.md](OPERATIONS.md) expands these contracts and names variants.

**Common ABI:** packed bytes are big-endian; C arrays use native types and caller-owned
capacities. FP32 uses nearest/ties-even and separate multiply/add. Checked C
compositions require disjoint buffers; scratch is disposable. Python errors raise;
standalone C returns `0/-1`; `t64_*` statuses follow `../t64_kernels.h`.

| Operations | Input → output; contract |
|---|---|
| `code_range`, `tile_scales_f32`, `pack_tiles*`, `unpack_tiles*` | Finite FP32 `[R,C]` ↔ 8×64 tiles, R%8=C%64=0. Offset-8 INT4/INT3 nibbles; column-group then row-block, four-column BE words then row, low nibble first. Append BE FP16/Q15 tile scales. INT3 remains nibble-sized. |
| Q15 serialization, `bridge_fp16_blob_to_q15` | **FP32 scale×32768 rounds directly, ties-even**, range 0..32767; zero reserved for zero tiles. Bridge preserves historical double-rounding as a control. Unrepresentable nonzero scales reject. |
| `q6_tile_accumulate`, `packed_bytes` | Integer dot×scale → floor(product/512) per group; byte estimator includes scales (dense3 option estimates only). |
| `pack_rows_int4_fp16`, `unpack_rows_int4_fp16`, `pack_rows_strict`, `expand_rows` | `[N,64]` ↔ 34-byte low-nibble-first rows + FP16 scale; strict export rejects erased nonzero rows. Expansion → 66-byte signed-code rows; reject nonzero codes with zero/subnormal scale. |
| `dequant_model_weights` | Supplied parameters → decoded tensors; pad/trim logical columns, explicitly transpose stacked experts/heads. No model execution. |
| Embedding `lookup`, `input_embedding` (Python/C) | IDs + uint32-bit table or Q15 tiles → FP32-bit rows; preserve copied signed zero, validate touched tiles. Callback sets hidden/e0 bits; tied-input path rejects. |
| `t64_quantize_act`, checked `t64_norm_quant`, `t64_rmsnorm`, RNE helper | FP32 vector → scale=max(absmax,1e-8)/8191, RNE(x×RN(1/scale)) clamped ±8191, 64-column sums, zero tail. Norm uses ascending sum(x²), inverse sqrt(mean+1e-6), `(x×inv)×gamma`. Checked variants validate before publication. |
| Projection `scores`, `t64_gemv_i4_q6_*`, Q6 epilogue | Tiled weights + int16 activation → checked int32 sum of group floors. R%8=0; width wrapper requires matching C%4=0. Atomic wrappers publish via scratch; base C may partially write. FP32=RN(RN(score)×RN(act_scale/64)), zero→+0. |
| `head`, `t64_head_stage_a/b`, head/final-norm `bind` | Complete groups; A materializes FP32, requantize before B. Float-head B selects lowest ID among equal rounded FP32 logits. Overflow invalidates token. Bindings consume/return bit-row state; Q6-head variant remains a comparison control. |
| `route_top1`, router adapter, `compare_routes` | Finite FP32 logits → **lowest expert ID on ties**, margin/gate. Adapter requires top_k=1. **ROUTE_MARGIN_EPSILON=0.01 is diagnostic only**; audits never force routes. |
| `gate`, `rne_div`, `router_input_bits/q30_core/gate_bits`, `sigmoid_q30_bits` | Experimental FP32 bits → winner/Q30 gate or FP32 bits. C supports 1..16 experts; exact delta→RNE Q8.24, clamp at 16, ten rounded squarings, RNE normalization. Sigmoid uses two-logit gate/complement. |
| `sco340_sqrt_f32_bits` | Nonnegative finite FP32 bits → correctly rounded sqrt bits; preserve ±0, reject invalid input. Integer-sqrt norm/gate variants substitute this operation. |
| `shifted`, `dispatch`, `combine`, `swiglu`, C SwiGLU | Independent batch shift; token/choice-major slots, capacity drop; FP32 slot×gate then ascending sums. SwiGLU rounds sigmoid, gate×sigmoid, then ×up. |
| `sco340_linear`, `residual_v2` | `[expert,token,K]`×`[expert,out,K]`, ascending-K FP32 product/sum. Residual=`x+(shared+routed)`; checked C stages output. |
| `attention`, `attention_host_c`, `AttentionCache` | Host double GQA `[head,pos,channel]`; absolute-position causal mask, consecutive KV repetition, max-subtracted exp, weighted sum then divide. Cache appends only after success. |
| `indices`, `mix`, Engram `multipliers/address/context` | Orders 2/3, vocabulary sentinel, SplitMix64 odd multipliers, wrapping uint32 products/xors/shifts/modulus; most recent left history. |
| Engram `lookup/scale/values/seeded_values/concat` | Address→34-byte codes/FP16→FP32; positive subnormals supported, zero scale requires zero codes. Seeded derives multipliers; concat emits `[token,512]`: order, head, channel. |
| Engram gate base/`_q30`/`_integer` | Normalized x/key dot×scale→sigmoid; output=`x+gate×value`. Variants replace host sigmoid/sqrt; checked publication uses scratch. |
| `schedule`, `trace`, `forward_trace`, `forward_passes`, `execute` | Config→ordered events/pass lineage. Executor prevalidates `(state,step,identity)→state` callbacks; orchestration only. |

From repository root (CPU NumPy/PyTorch and Clang):

```sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python -m unittest discover -s benchmarks/n64/kernels/abi_v2
```

Libraries build in NVM temporary directories with native CPU flags and are cleaned
at exit. Norm/head variants share symbols: build separately. [Port evidence and
remaining work](proof/PORTING_ARTIFACT.md).
