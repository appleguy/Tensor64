# Model cost calculator

scripts/model_cost.py derives dominant decode costs from the pinned configs in
docs/research/model_configs/manifest.json. It is a transparent bookkeeping
model for comparing architecture shapes. It is not a cycle simulator or a
tokens-per-second predictor.

## Run it

From the repository root:

~~~sh
python3 scripts/model_cost.py
python3 scripts/model_cost.py --context 128 --vocab-override 8192
python3 scripts/model_cost.py --context 128 --vocab-override 8192 \
  --width-multiplier 0.25 --depth-multiplier 0.5
python3 scripts/model_cost.py --weight-bits 3 --group-size 32 --json
~~~

The first command compares pinned reference checkpoints. vocab-override and
the width/depth multipliers create hypothetical descendants for sensitivity
analysis; they do not represent trained models or a selected Tensor64 target.
Hybrid layer counts preserve the source's approximate attention/mixer ratio.
Head counts and recurrent state size remain fixed as width scales; head
dimensions, hidden width, FFN width, and layer count are scaled.

## Accounting

The dominant linear matrix shapes come from each pinned config:

- Dense GQA: Q/K/V/O projections, gated SiLU/SwiGLU gate and up projections,
  down projection, and the tied vocabulary/output table.
- LFM2-style hybrid: the same FFN in each layer; GQA projections only on
  full-attention layers; gated short-convolution input/output projections and
  depthwise convolution on the remaining layers.
- Granite hybrid: its shared gated FFN on every layer; GQA projections on
  attention layers; Mamba input/output projections and depthwise convolution
  on Mamba layers.

The dense decode arithmetic proxy counts one MAC per active linear matrix
parameter and adds query-key and probability-value MACs over the configured
attention context. For an untied model, it excludes the input embedding table
from matrix MACs because generation looks up one row; the output table remains
a full projection. It excludes norms, activations, gating/nonlinear functions,
positional work, and most recurrent elementwise operations.

For a weight matrix with rows × columns, packed weights use
rows × ceil(columns × bits / 8) bytes. Symmetric quantization adds one scale
per output-row group (group-size elements); by default each scale is 2 bytes
(FP16). The model has no zero-point or directory overhead in this estimate.
Quantization is therefore an idealized representation, not a tested Tensor64
file format. Fewer weight bits also do not establish faster execution: unpack,
scale, conversion, and wider-accumulator work still need measurements.

State sizes use these explicit assumptions:

- KV: attention_layers × 2 × KV_heads × head_dim × context × state_bytes.
- Short-convolution history: mixer_layers × (kernel_size - 1) × channels × state_bytes.
- Granite recurrent state: Mamba_layers × Mamba_heads × Mamba_head_dim × state_size × recurrent_state_bytes.

The default KV/conv element is 2 bytes (BF16); the default Mamba recurrent
element is 4 bytes (FP32), matching the conservative state accounting used in
the report. The modeled per-token traffic sums one pass over active quantized
weights, a full KV context read and append, and a full read + write of
convolution and recurrent state. It omits activation/intermediate traffic and
does not claim all implementations touch every state byte. This is not a
rigorous lower bound or a calibrated bandwidth estimate. It also omits
cartridge and PI timing, RSP DMA, caching, and overlap. Dense
active_weight_bytes_per_token assumes the full active matrices are fetched
once each token; it should not be applied to a sparse model without
routed-expert accounting.

The script compares its dominant-matrix count to published parameter metadata
where available. Norms, biases, and small architecture-specific tensors explain
the remaining differences. Qwen3-0.6B's checkpoint stores a duplicate tied
lm_head; the calculator compares against the unique tied parameter count and
reports the raw stored-tensor count in JSON.

## Current interpretation

The source-config matrix totals match published unique parameter counts within
0.04% for the five implemented references. That supports the component-size
formulas, not an inference-speed prediction. An 8K-vocabulary,
quarter-width, half-depth descendant grid is useful for seeing how vocabulary,
mixing layers, and state footprint interact. Its numbers remain illustrative
until matched miniature models are trained and the required CPU/RSP kernels
and physical transfer path are calibrated.

For emulator context, the first ROM capture measured about 0.985M MAC/s in a
scalar VR4300 INT8 C loop and about 5.26 MB/s decimal for Ares ROM→RDRAM reads.
The raw records and timing qualifications are in
[`benchmarks/n64/results/`](../../benchmarks/n64/results/) and
[`PHASE0_DECISION_MEMO.md`](../PHASE0_DECISION_MEMO.md). These values should
not be plugged into this model as physical N64 compute or SC64 bandwidth.

Raw configs and immutable model revisions are listed in
docs/research/model_configs/manifest.json. The formula mappings follow the
public implementations in the [Transformers LFM2 source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py),
the [Granite hybrid source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/granitemoehybrid/modeling_granitemoehybrid.py),
and the [Mamba2 source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mamba2/modeling_mamba2.py).
