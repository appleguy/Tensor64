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

The dominant linear matrix shapes come from each pinned config or explicitly
identified source-card profile:

- Dense GQA: Q/K/V/O projections, gated SiLU/SwiGLU gate and up projections,
  down projection, and the tied vocabulary/output table.
- LFM2-style hybrid: the same FFN in each layer; GQA projections only on
  full-attention layers; gated short-convolution input/output projections and
  depthwise convolution on the remaining layers.
- Granite hybrid: its shared gated FFN on every layer; GQA projections on
  attention layers; Mamba input/output projections and depthwise convolution
  on Mamba layers.
- Qwen3.5 text path: its SwiGLU in every layer; gated q/K/V/output projections
  on full-attention layers; Gated DeltaNet q/k/v, output-gate, beta/decay,
  output, and depthwise-convolution matrices on linear-attention layers. It
  excludes the vision tower and optional multi-token prediction head.
- MobileMoE-S: dense GQA and tied readout, one shared SwiGLU expert per layer,
  and all 60 routed SwiGLU experts in stored bytes. Per-token MACs and active
  weight bytes include only the top 4 routed experts per layer, plus the router
  and shared path. Router weights remain FP32; other weights use the selected
  quantization assumption.

MobileMoE-S's repository `config.json` is gated. Its calculator profile is
transcribed from the [official model card](https://huggingface.co/facebook/MobileMoE-S-Base)
and pinned by the checkpoint revision in the manifest; it is not presented as
a downloaded config. The profile reconstructs 1,263,341,568 matrix parameters
and 272,437,248 active matrix parameters, versus the card's rounded 1.3B total
and 272M active counts. Its stored matrix estimate differs from the checkpoint
tensor total by 32,688 parameters (0.0026%), consistent with omitted small
implementation tensors. The reported shape is an accounting reference, not a
Tensor64 model recommendation.

For the INT4 representation, the QAT card reports group-32 weights, FP16
scales, FP32 routing, and a packaged file size of about 0.71 GB. The pinned
manifest's QAT tensor counts match this layout: the U8 count is exactly half
the profile's non-router matrix parameters, and the FP16 scale count is one per
32 non-router parameters. The calculator's 713.8 MB matrix estimate omits
32,688 BF16 norm/bias values (about 65 KB), so it is consistent with the
packaged file size. The model card's 0.68 GB value is its projected INT4
weight-only estimate, before packaged scales and other tensors.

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

The default KV/conv element is 2 bytes (BF16); the default Mamba/Gated DeltaNet
recurrent element is 4 bytes (FP32), matching the conservative state accounting
used in the report. Gated DeltaNet state uses one key-dimension × value-dimension
matrix per value head per linear-attention layer. The table retains the
mathematical `kernel_size - 1` minimum for convolution history. For Granite and
Qwen3.5, the calculator also accounts for the current Transformers
kernel-sized cache buffer and uses it in state-update traffic. The modeled
per-token traffic sums one pass over active weights, a full KV context read and
append, and a full read + write of convolution and recurrent state. For MoE,
it includes selected expert weights and all router weights; stored weight
bytes include every expert. This assumes one read of
each active matrix per token, but it does not mean those bytes must come from
external storage: retaining weights in RDRAM or cartridge SDRAM would reduce
external reads. It omits activation/intermediate traffic and does not claim all
implementations touch every state byte. This is not a
rigorous lower bound or a calibrated bandwidth estimate. It also omits
cartridge and PI timing, RSP DMA, caching, and overlap. The default 4-bit
weights use 2 bytes of scale metadata per 32-element group, while MobileMoE's
router remains FP32. Thus MobileMoE's modeled active weight bytes are higher
than the ideal 4-bit-only figure in the first report; the two figures use
different representation assumptions. The MoE row has explicit top-k
accounting; dense rows use all their matrices each token.

For this source-scale MobileMoE profile, active weight bytes split into
116.601 MB/token from always-active matrices and 39.813 MB/token from selected
experts. The tied output table alone accounts for 55.407 MB/token. If all
active weights were uncached and fetched once per token, a 10-second token
budget would require 15.64 MB/s of weight reads before accounting for compute,
synchronization, or other traffic. The calculator's linear and context
attention terms total about 276.37M MAC/token, or 27.64M MAC/s over that same
budget before nonlinear and recurrent operations. These are conditional
screening thresholds, not an I/O requirement if weights are cached and not a
prediction of SC64/N64 throughput. Compute, external reads, and synchronization
share the token budget; overlap must be measured. The always-active portion exceeds SC64's
documented 64 MiB SDRAM capacity, while the total stored weights are much
larger; an N64-sized descendant would need its own quality, routing, and
storage measurements.

The script compares its dominant-matrix count to published parameter metadata
where available. Norms, biases, and small architecture-specific tensors explain
the remaining differences. Qwen3-0.6B's checkpoint stores a duplicate tied
lm_head; the calculator compares against the unique tied parameter count and
reports the raw stored-tensor count in JSON.

## Current interpretation

The source-config matrix totals match published unique parameter counts within
0.04% for the six config-backed references. The card-derived MobileMoE-S
profile matches published tensor totals within 0.003%. That supports the
component-size formulas, not an inference-speed prediction. The Qwen3.5-0.8B
text-only matrix estimate is 752.34M parameters against 752.39M published text
parameters; the source-scale state estimate at context 128 is 18 MiB recurrent,
0.63 MiB minimum convolution history, and 1.5 MiB full-attention KV. The
current Transformers cache allocates a kernel-sized 0.84 MiB convolution
buffer, bringing its source-style context-128 state to 20.34 MiB instead of
the 20.13 MiB mathematical minimum. Where that source buffer size is known,
the traffic estimate counts its read/write cost; this is still a reference
implementation estimate, not an N64 runtime measurement. An 8K-vocabulary,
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
the [Mamba2 source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mamba2/modeling_mamba2.py), the [Qwen3.5 source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py), and the shared [linear-attention cache implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py). MobileMoE dimensions are from its [Base model card](https://huggingface.co/facebook/MobileMoE-S-Base); INT4 QAT precision assumptions follow the [MobileMoE paper](https://arxiv.org/abs/2605.27358) and [QAT card](https://huggingface.co/facebook/MobileMoE-S-QAT).
