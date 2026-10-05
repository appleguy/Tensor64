# Tensor64 research log

## 2026-10-04 — ML co-design infrastructure deep research report 1

Committed the first of two independent research reports on open-source infrastructure for Tensor64 ML workload performance modeling, rooflining, hardware/software co-design, and calibration against emulator plus physical-console measurements. The report recommends a calibrated multi-fidelity stack centered on a Tensor64-native cost model, ZigZag for early analytical/DSE integration, physical N64 measurements as timing authority, and later TVM + Timeloop/Accelergy once the prediction loop is trustworthy. See [ML co-design infrastructure Deep Research Report 1](ML_CODESIGN_INFRASTRUCTURE_DEEP_RESEARCH_REPORT_1_2026-10-04.md). Keep the second report separate as Report 2 so the two analyses can be compared explicitly before synthesis.

## 2026-10-02 — pinned MLX-LM reproduces the Smol layer-11 activation

Loaded the pinned affine groupwise INT4 checkpoint with MLX 0.24.2 / MLX-LM
0.22.4 and ran `model.layers[11](x, mask="causal")` on the saved N64 and
host-chain layer-10 input matrices. Both paths produce about 26.1k at p0/c507;
their MLX path difference there is -0.630859, close to the host oracle's
-0.701172. The full MLX path max/RMSE are 0.630859/0.00460233, with 24 values
over 0.01 and target max 0.0057745; the host path is 0.701172/0.00507320,
16 values over 0.01, target max 0.0066876. Thus the large activation is
present in the official quantized MLX path too, making an N64 pack/export
defect less likely. MLX-vs-host maxima are 1.43945 and 1.50977, concentrated
at p0/c507; target-position maxima are 0.001297 and 0.001411. This does not
isolate the substage or distinguish quantized-kernel accumulation from input
sensitivity. The JSON includes checkpoint/input hashes, dynamic runtime
versions, full metrics, and hashes of the persisted MLX output matrices. See
the [MLX comparison report](../benchmarks/n64/results/smol-layer11-mlx-path-diagnostic-2026-10-02.md).

## 2026-10-02 — real Smol layer 12 on Ares

Ran layer 12's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-11 output. Against a host calculation from that same input,
max error/RMSE are 0.0005798/0.00004561, with no values over 0.01 and target
position max 0.00004578. Instrumented stages totaled 979,997,921 guest ticks
(20.90662 guest-counter seconds); tracked peak memory is 5,625,828 bytes in
the 8 MiB map. Host layer 12 from the N64 input versus host-chain input has
max/RMSE 0.701172/0.00510907, with 22 values over 0.01. The maximum remains
at p0/c507 and target-position max is 0.007506. The p0/c507 host outputs
decreased by about 9.754 from layer 11, while retaining their 0.70117 path
difference. This records the activation's location in the current host paths,
not its cause. GPT-6.1 Sol Low verified hashes, metrics, capture chunks, timing,
and memory. See the [layer-12 Ares report](../benchmarks/n64/results/ares-v148-smol-layer12-captured-input-g64-8m-2026-10-02.md).

The probe Ares process closed after its completion markers. At 08:21 PDT,
machine-wide CPU was 21.25% busy in one snapshot (not a sustained average),
NVM had 1.8 TiB available, and neither the prior prompt-demo PID nor an Ares
probe process was present. The next numeric diagnosis can compare the pinned
MLX path at the layer-11 transition; then continue with layer 13.

## 2026-10-02 — real Smol layer 11 on Ares

Ran layer 11's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-10 output. Against a host calculation from that same input,
max error/RMSE are 0.0006304/0.00004453, with no values over 0.01 and target
position max 0. Instrumented stages totaled 980,068,417 guest ticks
(20.90813 guest-counter seconds); tracked peak memory is 5,625,828 bytes in
the 8 MiB map. Host layer 11 from the N64 input versus host-chain input has
max/RMSE 0.701172/0.00507320, with 16 values over 0.01; N64 output versus
host-chain output has the same max and 16 exceedances. The maximum is at
p0/c507, 13 exceedances are at position 0, and target-position max is
0.006688. Compared with layer 10, this is an observed increase in the
host-path difference while same-input arithmetic error stays small. GPT-6.1
Sol Low independently verified files, metrics, hashes, timing, and memory.
Higher reasoning may help a future causal diagnosis; it was not needed to
document this measurement. See the [layer-11 Ares report](../benchmarks/n64/results/ares-v148-smol-layer11-captured-input-g64-8m-2026-10-02.md).

The probe Ares process was closed after its completion markers; the user's
prompt-demo process was preserved. The machine-wide CPU snapshot at 03:23 PDT
was 18.75% busy, with 1.8 TiB available on NVM. The next probe is layer 12,
from the exact captured N64 layer-11 output and a separate host-chain input.

## 2026-10-02 — real Smol layer 10 on Ares

Ran layer 10's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-9 output. Against a host calculation from that same input,
max error/RMSE are 0.0009537/0.00008050, with no values over 0.01 and target
position max 0.000007629. Instrumented stages totaled 980,052,555 guest ticks
(20.90779 guest-counter seconds); tracked peak memory is 5,625,828 bytes in
the 8 MiB map. Host layer 10 from the N64 input versus host-chain input has
max/RMSE 0.020348/0.0014963, with six values over 0.01; N64 output versus the
host chain has max/RMSE 0.020279/0.0014957, with five over 0.01. The host-path
maximum is smaller than layer 9's, but RMSE and threshold count are higher.
Treat this as a changed distribution, not overall improvement or monotonic
attenuation. A targeted GPT-6.1 Sol Low review independently checked the
metrics and supported this bounded interpretation. See the [layer-10 Ares
report](../benchmarks/n64/results/ares-v148-smol-layer10-captured-input-g64-8m-2026-10-02.md)
for exact comparisons, hashes, and memory caveats.

The probe Ares process was closed after its completion marker; the user's
prompt-demo process was preserved. A machine-wide CPU sample at 03:09 PDT was
21.09% busy, with 1.8 TiB available on NVM. The next block probe is layer 11,
from the exact captured N64 layer-10 output and a separate host-chain input.

## 2026-10-02 — real Smol layer 9 on Ares

Ran layer 9's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-8 output. Against a host calculation from that same input,
max error/RMSE are 0.0008850/0.0001062, with no values over 0.01 and target
position max 0.0004911. Instrumented stages totaled 980,003,006 guest ticks
(20.90673 guest-counter seconds); tracked peak memory is 5,625,828 bytes in
the 8 MiB map. Host layer 9 from the N64 input versus the host-chain input
has max/RMSE 0.026917/0.0012736, with one value over 0.01 at p25/c507;
target-position max is 0.003052. N64 layer 9 versus the host chain has max
0.026947 and target-position max 0.003141.

The host path max and count above 0.01 are lower than layer 8's 0.065948 and
two values. A targeted GPT-6.1 Sol Low review supports describing this as
observed attenuation at layer 9 while leaving numerical sensitivity open;
this is not resolution, monotonic convergence, FP32-rounding attribution, or
evidence about final logits or output quality. See the [layer-9 Ares report]
(../benchmarks/n64/results/ares-v148-smol-layer9-captured-input-g64-8m-2026-10-02.md)
for hashes, exact comparisons, and memory caveats.

The probe Ares process was closed after its completion marker; the user's
prompt-demo process was preserved. The machine-wide CPU sample at 02:42 PDT
was 17.82% busy. All project data and outputs remain on NVM. The next block
probe for the handoff is layer 10 from the genuine captured N64 layer-9 output.


## 2026-10-02 — real Smol layer 8 on Ares

Ran layer 8's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-7 output. Against the host FP32 oracle from the same input,
max error/RMSE are 0.0005693/0.00006428, with no values over 0.01 and target
position max 0.0005032. Instrumented stages totaled 979,975,761 guest ticks
(20.90615 guest-counter seconds); tracked peak memory is 5,625,828 bytes in
the 8 MiB map. Host layer 8 from the N64 input versus the host-chain input has
max/RMSE 0.065948/0.001168, with two values over 0.01 at p25/c260 and p25/c507;
N64 layer 8 versus the host chain through layer 8 has max 0.065948 and target
position max 0.002969. The same two-coordinate path sensitivity remains an
open numerical finding, not an attribution to one layer or a correctness
failure. See the [layer-8 Ares report](../benchmarks/n64/results/ares-v148-smol-layer8-captured-input-g64-8m-2026-10-02.md).
The next gate is layer 9 from the captured N64 output. The probe Ares process
was closed; the user's prompt-demo remains running. Machine-wide CPU stayed
below 70%, and all data are on NVM.

## 2026-10-02 — real Smol layer 7 on Ares

Ran layer 7's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-6 output. Against the host FP32 oracle from the same input,
max error/RMSE are 0.0007553/0.00007327, with no values over 0.01 and target
position max 0.0003084. Instrumented stages totaled 979,947,446 guest ticks
(20.90555 guest-counter seconds); tracked peak memory is 5,625,828 bytes in
the 8 MiB map. Host layer 7 from the N64 input versus the host-chain input has
max/RMSE 0.068604/0.0010213, with two values over 0.01 at p25/c260 and p25/c507;
N64 layer 7 versus the host chain through layer 7 has max 0.068604 and target
position max 0.002269. The same two-coordinate path sensitivity remains an
open numerical finding, not an attribution to one layer or a correctness
failure. See the [layer-7 Ares report](../benchmarks/n64/results/ares-v148-smol-layer7-captured-input-g64-8m-2026-10-02.md).
The next gate was layer 8 from the captured N64 output. The probe Ares process
was closed; the user's prompt-demo remains running. Machine-wide CPU stayed
below 70%, and all data are on NVM.

## 2026-10-02 — real Smol layer 6 on Ares

Ran layer 6's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-5 output. Against the host FP32 oracle from the same input,
max error/RMSE are 0.0004770/0.00007987, with no values over 0.01 and target
position max 0.0001509. Instrumented stages totaled 979,936,885 guest ticks
(20.90532 guest-counter seconds); tracked peak memory is 5,625,828 bytes in
the 8 MiB map. Host layer 6 from the N64 input versus the host-chain input has
max/RMSE 0.069489/0.0009326, with two values over 0.01 at p25/c260 and p25/c507;
N64 layer 6 versus the host chain through layer 6 has max 0.069489 and target
position max 0.002313. The same two-coordinate path sensitivity remains an
open numerical finding, not an attribution to one layer or a correctness
failure. See the [layer-6 Ares report](../benchmarks/n64/results/ares-v148-smol-layer6-captured-input-g64-8m-2026-10-02.md).
The next gate is layer 7 from the captured N64 output. The probe Ares process
was closed; the user's prompt-demo remains running. Machine-wide CPU stayed
below 70%, and all data are on NVM.

## 2026-10-02 — real Smol layer 5 on Ares

Ran layer 5's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-4 output. Against the host FP32 oracle from the same input,
max error/RMSE are 0.0005183/0.00005601, with no values over 0.01 and target
position max 0.0003673. The instrumented stages totaled 980,030,595 guest
ticks (20.90732 guest-counter seconds) and reported 5,625,828 tracked peak
bytes in the 8 MiB map. Host layer 5 from the N64 input versus the host-chain
input has max/RMSE 0.071167/0.0008572 and two values over 0.01 at p25/c260 and
p25/c507; N64 layer 5 versus the host chain through layer 5 has max 0.071106
and p36 max 0.001760. Keep these path comparisons separate; do not infer
per-channel amplification or subtract pairwise maxima/RMSEs. The [layer-5
Ares report](../benchmarks/n64/results/ares-v148-smol-layer5-captured-input-g64-8m-2026-10-02.md)
records the hashes and buffers. The next gate is layer 6 from the captured
N64 output. The probe Ares process was closed; the user's prompt-demo remains
running. Machine-wide CPU samples stayed well below 70%, and all data are on
NVM.

## 2026-10-02 — real Smol layer 4 on Ares

Ran layer 4's complete causal 37-position pass in Ares v148 from the exact
captured N64 layer-3 output. Against the host FP32 oracle from the same input,
max error/RMSE are 0.0004499/0.00004869, with no values over 0.01 and target
position max 0.0001747. The instrumented stages totaled 979,939,530 guest
ticks (20.90538 guest-counter seconds) and reported 5,625,828 tracked peak
bytes in the 8 MiB map. Host layer 4 from the
N64 input versus the host-chain input has max/RMSE 0.071289/0.0007959 and two
values over 0.01 at p25/c260 and p25/c507; N64 layer 4 versus the host chain
has max 0.071289 and p36 max 0.001454. Keep these path comparisons separate;
do not infer per-channel amplification or subtract pairwise maxima/RMSEs. The
[layer-4 Ares report](../benchmarks/n64/results/ares-v148-smol-layer4-captured-input-g64-8m-2026-10-02.md)
records the hashes and buffers. The next gate is layer 5 from the captured
N64 output. The probe Ares process was closed; the user's prompt-demo remains
running. Machine-wide CPU samples were 25.9% busy, and all data are on NVM.

## 2026-10-02 — FP64 layer-2 replay and real Smol layer 3 on Ares

Replayed layer 2 from both exact FP32 input buffers with host FP64 arithmetic.
The FP64 path difference (N64-input path minus host-chain path) remains at
p25/c260 = -0.013364 and p25/c507 = +0.069625; full-prefix max/RMSE are
0.069625/0.0006303 and p36 max is 0.001022. The FP32 host values were
0.065125/0.0006055/p36 0.0009440. The high-precision result is modestly
larger. It uses identical input matrices and packed weights, but recomputes
INT16 scales/codes at the same projection boundaries and changes reduction
order, so it is not an isolated FP32-rounding experiment. GPT-6.1 Sol Low
reviewed the code and found no input/weight substitution; it advised the same
cautious interpretation. See the [FP64 layer-2 report](../benchmarks/n64/results/host-fp64-smol-layer2-input-sensitivity-2026-10-02.md).

Then ran the full causal 37-position layer-3 block in Ares from the captured
N64 layer-2 output. Same-input max/RMSE are 0.0003921/0.00004946, with no
values over 0.01 and a p36 max of 0.0001089. The instrumented stages totaled
979,798,161 guest ticks (20.90236 guest-counter seconds), with 5,625,828
tracked peak bytes in the 8 MiB map.
Host layer 3 from the N64 input versus host layer 3 from the host-chain input
has max/RMSE 0.071381/0.0007144, with two values over 0.01 at p25/c260 and
p25/c507; the p36 max is 0.001198. N64 layer 3 versus the host chain has max
0.071289, RMSE 0.0007140, and p36 max 0.001192. Keep the same-input and
chained-path metrics separate; do not subtract pairwise metrics or infer
channel-wise amplification. See the [layer-3 Ares report](../benchmarks/n64/results/ares-v148-smol-layer3-captured-input-g64-8m-2026-10-02.md).

Layer 4 has since run from the genuine captured N64 layer-3 output; see the
[layer-4 Ares report](../benchmarks/n64/results/ares-v148-smol-layer4-captured-input-g64-8m-2026-10-02.md).
The next gate is layer 5 from the captured N64 output while keeping the same
host-chain comparison. The probe Ares process was closed;
the user's prompt-demo process remains running. System CPU samples stayed
below 30% busy during this work, and all new data are under `/Volumes/NVM`.

## 2026-10-02 — real Smol layers 1 and 2 run from captured N64 activations

Captured all 37 × 576 FP32 outputs from the N64 layer-0 prefix, then used the
genuine N64 matrix as layer-1 input. Layer 1 matches a host calculation from
those identical inputs with max absolute error 0.001740, RMSE 0.0000721, and
zero values over 0.01; the final target-position max is 0.0000038. A host
layer-1 pass from the N64 layer-0 output differs from the host two-layer chain
by max 0.005024 and RMSE 0.0002255, with no values over 0.01. Its 37-position
Ares instrumented stages totaled 979,750,212 ticks (20.901 guest-counter
seconds), with 5,625,828 tracked peak
bytes in the 8 MiB map.

Layer 2 then ran from the captured N64 layer-1 matrix. Against the host oracle
using those same inputs, max absolute error is 0.006226, RMSE 0.0000610, and
zero values exceed 0.01; the final target-position max is 0.000103. A separate
host input-path comparison shows an unresolved sensitivity at prefix position
25: two values exceed 0.01, with host-from-N64 versus host-chain max 0.065125;
N64 layer 2 versus the host three-layer chain is max 0.071350, RMSE 0.0006393.
At the final target position, the latter max is 0.000974. Do not subtract
pairwise maxima or RMSEs to infer a layer's contribution. The 37-position
layer-2 Ares instrumented stages totaled 979,814,165 ticks (20.903
guest-counter seconds), with 5,625,828
tracked peak bytes in the 8 MiB map. The outliers are p25/c260 and p25/c507.
A targeted GPT-6.1 Sol Low review assesses the same-input result as small
implementation error and the host-chain result as numerical sensitivity to the
upstream input path, not a demonstrated correctness defect; this is not a
release-acceptance decision. Individual channel deltas do not establish
amplification because layer 2 mixes channels and positions. The higher-
precision host replay is now recorded in the newer entry above. Layer 3 has
also completed, and the next run should preserve the same input-path split for
layer 4.

The [layer-2 report](../benchmarks/n64/results/ares-v148-smol-layer2-captured-input-g64-8m-2026-10-02.md)
records the exact ROM/log/output hashes and same-input versus chained
comparisons. The machine remained below the 70% sustained system CPU limit;
the user-owned prompt-demo Ares process stayed untouched. These are
component-level emulator checks, not full
model inference or physical-console performance. The one-shot cloud-handoff
heartbeat was later canceled at the user's direction; the user will start the
transition manually. The current packet is
[`CLOUD_HANDOFF_2026-10-02.md`](CLOUD_HANDOFF_2026-10-02.md).

## 2026-10-02 — full causal Smol layer-0 prefix validated in Ares

Extended the pinned SmolLM2-135M-Instruct groupwise INT4 probe from the final
prompt position to all 37 causal positions. For each target `t`, N64 attention
uses only K/V positions `0..t`, preserving the original RoPE position. The
full 37 × 576 layer-0 output is finite and differs from an independent host
arithmetic oracle by at most 0.000838 (RMSE 0.000086); zero values exceed 0.01.
The host path separately recomputes the final query and agrees exactly with
the full-prefix target at FP32 output resolution.

The corrected layer-0 instrumented stages totaled 978,117,535 guest ticks
(20.867 guest-counter seconds at 46.875 MHz). A targeted GPT-6.1 Sol Low review
found no material causal-indexing or same-width in-place projection defect,
but identified that the first timing result double-counted projection work and
that a Python last-position comparison was tautological. The quantization
timer now measures only each vector's quantization and group sums, and the host
oracle recomputes the one-query path independently. The corrected Ares run
completed with all gates finite and the corrected full-prefix result above.
An earlier 1,857,565,010-tick / 39.63-second total is invalid and must not be
used. Machine-wide CPU stayed below the user's 70% sustained ceiling; the
preexisting prompt-demo Ares process was preserved.

The [full-prefix report](../benchmarks/n64/results/ares-v148-native-macos-arm64-smollm2-layer0-causal-prefill-g64-8m-2026-10-02.md)
records the corrected timing, memory accounting, caveats, ROM/log and oracle
hashes. That was the immediate next gate when the layer-0 entry was written;
the later layer-1 and layer-2 captures and current diagnostic are recorded in
the newer entry above. The remaining path is all layers, final norm, tied
vocabulary projection, bounded weight movement, tokenizer/template
integration, and generated text. The active model pair remains
SmolLM2-135M-Instruct first and LFM2.5-230M second; scratch and
student/teacher training stay deferred.

## 2026-10-01 — native arm64 C dense-GQA replay

Added a native macOS/arm64 host harness around the production C decoder and compared three contraction/optimization builds against the dense seed-42 NumPy reference and Ares trace on a fixed token prefix through position 56. Every build matches all 54 checked prefix predictions and all 357,504 activation codes from Ares, while preserving 14,592 ordered trace events / 1,460,739 values. The strict no-contraction and exploratory fast/no-contraction variants first differ from Ares at p0/l0 `ffn_product[28]` by one ULP; contraction enabled first differs at the p0/l0 attention score, where its value matches NumPy. Across all builds, NumPy code mismatches remain concentrated at p56 (130 values across 11 projection events), including the known near-half gate quantization boundary. These results localize numerical-path divergence but do not select a contract or explain the later full-logit discrepancy. The prefix predictions are not fed back, and the harness produces no timing evidence.

The completed comparison, flags, assembly scan, FP environment, traces, and caveats are in the [native C replay report](../benchmarks/n64/results/native-c-dense-gqa-numeric-replay-2026-10-01.md). A p0-only host FFN substep trace is preserved, but the paired Ares scalar capture was interrupted before completion and is intentionally not treated as evidence. Next, complete that bounded Ares p0 capture and compare `expf`, denominator, sigmoid, SiLU, and product bits. Use GPT-6.1 Sol Medium to review the distilled mechanism before changing the numerical contract; Astra is not indicated for this bounded experiment.

## 2026-10-01 — dense-GQA host/Ares numerical trace

Added opt-in bit-pattern traces through the C N64 decoder and matching host reference for positions 0–56 of the dense seed-42 trajectory. The native macOS/arm64 Ares v148 trace ROM used a 4 MiB RDRAM map, the fixed prompt IDs `[41, 78, 4362, 1405]`, and generated 100 greedy tokens. The target log contains 100 token records, a DONE marker, and zero warnings. Three gzip-preserved host traces compare against the same target capture; each comparison has 14,592 matched events, 1,460,739 matched values, identical event ordering, and no missing values. All three host reduction modes match all 100 generated IDs.

With the original NumPy reductions, the first bitwise FP32 mismatch is position 0, layer 0 `attention.scores.head1`, at 2.98e-8; preceding Q/K traces match. The first observed activation-code mismatch is position 56 (reported output ordinal 53), layer 4 FFN gate input index 107: host input/scale gives −62.499992 and code −62, while target gives −62.500015 and code −63. This is consistent with reduction/rounding differences amplified at a dynamic quantization boundary; it does not establish that this one code crossing explains the later full-logit discrepancy.

Sensitivity references with sequential attention reductions, then sequential attention plus RMSNorm reductions, move the first FP32 mismatch to `ffn_input` and `ffn_product` at position 0; the first activation code mismatch remains at position 56 in the attention-only variant and moves to position 24 at the readout embedding in the scalar-FP32 variant. These are host-only sensitivity experiments, not fixes or a selected math contract. Keep execution/token parity, the failed provisional dense full-logit tolerance (`0.067192078` against a provisional `1e-5`), and unresolved canonical numeric parity as separate gates. GPT-6.1 Sol Medium reviewed the distilled findings; no Astra review is needed yet. The next discriminating experiment is a native arm64 C host harness for the same decoder math with explicit FP32 and rounding settings, compared against NumPy and Ares on a fixed token prefix.

The [trace report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-dense-gqa-numeric-trace-0-56-seed42-3word-4m-2026-10-01.md) records reproduction commands and ROM/log/reference/comparison hashes. Large uncompressed diagnostic files were replaced with gzip-preserved sources after rerunning all three comparisons against the compressed files.

Checked for the optional physical-console pass on the current Mac: `/dev/cu.usbmodem7101` identifies in the USB tree as an Espressif USB JTAG/serial device, not a positively identified SC64 interface, and no SC64 deployer executable is installed. No commands were sent to that device and no physical N64 measurement was claimed.

## 2026-10-01 — matched dense-GQA Ares decoder control

The dense-GQA seed-42 checkpoint was exported as a 2,003,024-byte, 56-tensor INT8 v2 pack and decoded with the same CPU INT8 non-readout plus direct compact-INT8 RSP readout route as the hybrid. On the fixed three-word prompt with 100 greedy tokens and 4 MiB RDRAM, both routes match all 100 host token IDs. Dense measured 14,060,279 median guest ticks per incremental `decoder_step`; the prior hybrid direct-readout median is 13,446,691. Dense reports 393,216 B FP32 KV, no convolution history, and 2,477,200 B requested live allocation. These separate Ares captures use different model checkpoints and support only an implementation comparison, not an architecture performance conclusion or physical N64 claim.

The dense extended diagnostic captured nine complete vocabulary vectors (73,728 values). It found a 0.067192078 maximum absolute host difference at sampled intermediate outputs 53–80, while outputs 0, 49, and 99 were within roughly 2e-6. All 100 greedy IDs and sampled top-two IDs match, but full-logit parity fails the provisional 1e-5 gate. Repeating the selected-vector path with scalar CPU readout produced byte-identical vectors to direct RSP readout, so the readout backend is not the source. The first divergent intermediate is unknown; attention accumulation and activation differences remain hypotheses.

GPT-6.1 Sol Medium reviewed this distillation. It recommends a fixed-token-prefix host/Ares replay with per-layer outputs and KV traces through the discrepancy window, narrowing to Q/K/V, attention scores, softmax probabilities, and weighted values to find the first divergence. It assesses Medium as sufficient and Astra as unnecessary absent a newly revealed difficult mechanism. See the [decoder comparison and reports](../benchmarks/n64/README.md#matched-dense-gqa-control) and [updated decision memo](PHASE0_DECISION_MEMO.md).

## 2026-09-30 — project initialization

### State

- Initialized the private `appleguy/Tensor64` repository.
- Preserved the original project brief at `docs/PROJECT_BRIEF.md`.
- The workspace is an M2 Ultra Mac Pro (arm64); Ares is installed natively.
- At the initial project checkpoint, the native MIPS GCC toolchain was complete but SDK integration and ROM benchmarks were pending. The later first-native-ROM entry below records their completion. An x86-emulated container attempt failed inconsistently and was stopped; it will not be used for benchmark results.
- Model configs and HF revision metadata have been snapshotted for the public candidates. Several Meta/Google model repositories gate the raw config or weights even though their model cards and API metadata are public.
- No architecture or inference runtime has been selected.

### Initial hypotheses to test

1. Vocabulary and output projection may dominate the useful active-weight cost of a very small dense model.
2. Hybrid recurrent/convolutional blocks may lower persistent state and weight traffic, but RSP suitability must be measured rather than assumed.
3. Cartridge capacity alone does not establish an MoE advantage; expert fetch latency, routing, staging, and reuse determine whether sparse capacity is useful.
4. Matched miniature descendants are required before attributing language-quality differences to architecture.

### Next evidence

- Source-derived config and component accounting for the named current models.
- N64 CPU/RSP/emulator/storage capabilities and reproducible benchmark route.
- Prior-art audit of Legend of Elya and Colibri.
- A shared comparison protocol for any local checkpoint evaluations.

## 2026-09-30 — first architecture and hardware synthesis

See [the Phase 0 first report](PHASE0_FIRST_REPORT.md) for the evidence table and assumptions. Main update: SummerCart64 SD-sector commands can stage model pages at a selected cartridge address, so its 64 MiB SDRAM is a bank/window capacity rather than a hard limit on total checkpoint bytes. The per-token active weight traffic and real cartridge-to-RDRAM rate remain the limiting quantities to measure.

Current experimental shortlist is LFM2-style convolution + sparse attention and a deep/thin GQA Transformer, trained as matched small descendants with a deliberately smaller tokenizer. The released Granite Mamba2 and Qwen3.5 DeltaNet checkpoints demonstrate that hybrid state is not automatically small: their published-size recurrent state is too large for N64 RDRAM. A miniature sparse model remains a required control, not a presumed winner.

The prior-art audit found useful emulator results in Legend of Elya and weight-ownership/prefetch contracts in Colibri. Those findings influence the benchmark plan but do not select Tensor64's model architecture. All Elya timing values are Ares emulator results, not physical N64 measurements.

## 2026-09-30 — emulator timing fidelity

The live CEN64 `master`/`HEAD` still resolves to `e0641c8452a3ae8edcd2bf4e46794bb4eaafc076` (checked 2026-09-30). CEN64 calls itself cycle-accurate and models VR4300 cycles, making it a candidate for scoped CPU/core timing experiments. Its PI timing is explicitly heuristic (`bytes_to_copy / 2 + 100`, “Assume ~2 bytes/clock?”), and PI DMA data is copied wholesale on completion rather than incrementally. The inspected RI/RDRAM paths are direct reads/writes; that inspection does not establish a realistic arbitration/contended-bandwidth model. See [CEN64 PI](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/pi/controller.c), [RI](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/ri/controller.c), and [VR4300](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/pipeline.c) source.

Use Ares as the practical libdragon functional emulator and for reproducible guest-side CP0/VI comparisons. Ares is recommended by libdragon for homebrew hardware compatibility and focuses on accuracy/preservation, but is not documented as cycle-accurate. Thus Ares timing is emulator evidence. CEN64 can be investigated for selected CPU/core timing cross-checks; neither emulator supports a validated end-to-end performance prediction of Tensor64 plus the SC64 SD→cart→PI→RDRAM path. Representative costs, especially DMA, contention, and streaming, need physical N64+SC64 calibration before performance rankings are treated as predictive.

The conclusion was reviewed by GPT-6.1 Sol against this source summary. It agreed with the boundary and advised phrasing the RI/RDRAM finding as “does not establish realistic arbitration” rather than asserting arbitration is wholly absent.

## 2026-09-30 — first native ROM benchmark capture

The native libdragon integration produced a bootable ROM and completed an Ares v148 run on macOS/arm64. ROM SHA-256: `9f15ac39af456a5feeafa916ac367263bf670a3381b86d9f7a195bab76fe00ec`. The raw guest log and reproducible summary are in [`benchmarks/n64/results/`](../benchmarks/n64/results/); `summarize_results.py` derives medians from the `T64BENCH` records.

Guest-counter observations (46.875 MHz as reported by libdragon):

- Scalar VR4300 C signed-INT8 dot: approximately 0.985 million MAC/s for each 65,536-MAC sample, with five N shapes and distinct operand slices. This is a compiler/code-shape Ares baseline, not an optimized GEMV or physical N64 rate.
- CPU FP32 vs RSP Q16.16 4×4 transform proxy: median 423,620 vs 71,454 guest ticks for 32,768 MACs (5.93× interval ratio). It is not a matched quantized comparison: arithmetic formats differ, the timed RSP interval begins after input DMA, and sanity/correctness covers one input.
- RSPQ transfer commands with wait: roughly 1.5k ticks for 32–512 bytes; dispatch and synchronization dominate these tiny requests. Do not treat these as standalone raw-DMA latency or scale them linearly to a tiled kernel.
- PI ROM→RDRAM: 5.19 MB/s at 4 KiB, increasing to approximately 5.26 MB/s for 64 KiB–1 MiB. One distinct offset exists for a full 1 MiB read. This is Ares guest timing of an ordinary ROM path and does not measure SC64 or hardware contention.

GPT-6.1 Sol reviewed this evidence distillation and agrees that neither model architecture nor RSP-vs-CPU execution should be selected from these data. It ranked a matched tiled INT8 GEMV as the highest-value next measurement. Its requested controls now appear in [`PHASE0_DECISION_MEMO.md`](PHASE0_DECISION_MEMO.md): exact int32 output/accumulation semantics and full-vector oracle checks; scalar and optimized CPU paths with disassembly; cache coherency and ownership accounting; sustained multi-matrix schedules; an actual DMEM workspace budget; and projection-, FFN-, and vocabulary-head shapes. The evidence could choose provisional kernels/tiles, but could not rank architecture quality, predict hardware speed, or settle INT4 and PI streaming.

The executable model-cost calculator now accounts for untied embedding lookup as a single row, attention MACs using query width, LFM2/Granite convolution history, KV append, and explicitly named modeled state traffic. Source-model matrix totals match the published unique counts within 0.04%. A hypothetical scaled descendant grid remains illustrative; it is not a trained quality ranking or throughput prediction. Details and limitations are in [`MODEL_COST_CALCULATOR.md`](research/MODEL_COST_CALCULATOR.md).

### Next evidence

1. Matched tiled CPU/RSP INT8 GEMV across candidate input/output shapes, with correctness/checksum and full-path plus component guest-counter intervals.
2. The same ROM on physical N64, followed by SummerCart64 SD staging and cartridge PI measurements if hardware is available.
3. Matched training miniatures for deep/thin GQA and convolution + periodic GQA. Keep tiny sparse routing as a separate control.
4. Revisit scale, runtime, and architecture only after hardware and model evidence support a decision.

## 2026-09-30 — matched tiled INT8 GEMV capture

The ROM now compares CPU and RSP GEMV for 64×64, 384×128, 512×128, 128×512, 256×256, and 8,192×256 shapes. It uses five signed input patterns per shape, including all −128 weights with activations −128 and +127. An independent int64 oracle compares every output value; all 30 records report zero mismatches across CPU INT8, scalar/unrolled INT16, cached-alias CPU, and RSP paths.

The RSP runs all output tiles in one RSPQ command, loading the activation once and using 2 KiB weight tiles. Its full invocation interval includes activation ownership invalidation/preparation, dispatch, activation and weight DMA, tiled compute, output DMA, and wait. The fixture matrix is stored as INT8 but widened in full to INT16 outside the timed interval. Therefore the capture answers a dense GEMV executor question under Ares, not packed low-bit throughput.

Final raw log: [`ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.log`](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.log). Derived report: [`ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md`](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md). ROM SHA-256: `9977f140aeda4d51d2a005b47fed8270b885dfdb445f447e6f840b8a8e81b2f4`. The clean capture reports 8 MiB RDRAM with an Expansion Pak and no Ares cache-coherency or memory-size warnings. The ROM checks for the Expansion Pak and skips the 8K head when only 4 MiB is available; a full 4 MiB run has not yet been captured.

Ares five-sample medians put the uncached INT8 CPU path at 2.67×–4.61× the full RSP invocation ticks across the six shapes. This is an emulator-only observation and supports only a provisional dense-GEMV RSP assignment in the Ares prototype. It does not rank architecture quality or predict console throughput. Cached-alias CPU values were recorded with ownership invalidations but remain emulator-specific; they do not select a physical cache policy.

During bring-up, the first multi-tile command hung because its DMA helper's `jal` replaced the RSPQ return address. The kernel now saves/restores `ra` around helper calls and all output tiles run within one RSPQ command. Subsequent Ares cache warnings were traced to switching buffers from cached-alias reads back to uncached writes; invalidating aliases before those writes and at the initial ownership boundary removed them. The 8K head demonstrates the Expansion Pak memory requirement, not a 4 MiB fit.

The built RSP ELF gives an exact DMEM data image: `_data_start=0xa4000000`; shared RSPQ data through `_ovl_data_start=0xa4000200` is 512 B; the overlay header is 32 B; `GEMV_STATE` is 0xc40=3,136 B, containing a 2 KiB weight tile, 1 KiB activation, and 64-byte output; saved-state end is `0xa4000e60`. Total `.data` is 3,680 B of the 4,096-byte DMEM, leaving 416 B. This confirms the current tile is already included in the 0xc40 reservation. A packed path cannot add a separate packed tile next to the current buffers without redesigning/streaming its scratch.

GPT-6.1 Sol reviewed the distilled measurements and this ELF map. It recommends loading the packed logical tile into existing weight scratch and unpacking one eight-weight vector directly into INT16 lanes, preserving activation/output buffers and initial tile dimensions. For the scale study, begin with per-row scaling, then group length 64, then 32. Apply group scales to each group's partial sum before combining; hold nibble encoding, activation precision, fixed-point scale representation, rounding, and overflow semantics constant across the grid. The implementation should compare quantized arithmetic to an independent integer oracle, and compare numerical error to the floating-point block separately. The shortlist remains deep/thin GQA versus short-convolution + periodic GQA, with a tiny sparse storage control; no architecture or runtime is selected.

### Next evidence

1. Specify and benchmark packed signed INT4 with an explicit scale-group grid, CPU and RSP paths, and full-path ownership/dispatch costs.
2. Add the complete width-128 SwiGLU FFN block, including gate/up/down projections, scales, activation, intermediate movement, and output consumption.
3. Reconcile packed resident layout and complete-block temporaries with 4 MiB and 8 MiB RDRAM budgets.
4. Run the same ROM on physical N64+Expansion Pak+SummerCart64 if hardware is available; measure CPU/RSP, PI, SD staging, and useful overlap separately.
5. Train/evaluate matched miniature dense GQA and short-convolution + periodic GQA after kernel costs are sufficiently characterized.

## 2026-09-30 — initial packed INT4 scalar-decoder capture (historical)

The first packed INT4 implementation is complete and captured under native macOS/arm64 Ares v148. It uses signed two's-complement nibbles from −8 through 7, lower/even input columns in the low nibble, signed INT8 activations widened to INT16, and non-saturating int32 accumulation. The CPU unpacks scalar nibbles; the RSP currently extracts packed fields in GPRs and writes eight lanes through MTC2 before each vector dot. The packed kernel reuses the existing 2 KiB DMEM weight scratch; its data image remains 3,680 of 4,096 bytes, leaving 416 bytes.

The 4 MiB run reports `rdram_bytes=4194304`, Expansion Pak absent, a completion marker, and zero cache/memory warnings. All 30 CPU/RSP shape-pattern results match the independent int64 oracle. The 8K×256 output head contains 1,048,576 packed bytes and completed as 32 commands of 256 rows. This establishes that the benchmark head working set fits the Ares 4 MiB map, not whole-model residency or physical-hardware performance. ROM SHA-256: `5d38d74806fab9151d50f9f90fce54fa4259c1fc462799d12aeccb522829cea3`. See the [4 MiB raw capture](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.log) and [derived report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.md).

Five-sample medians for the packed RSP invocation versus the same-run widened-INT8 RSP invocation are 25,321 vs 11,793 ticks for 64×64 projection (2.15×), 264,956 vs 95,999 for QKV (2.76×), 352,738 vs 127,233 for FFN expansion (2.77×), 330,832 vs 106,768 for FFN contraction (3.10×), and 337,767 vs 113,202 for 256×256 projection (2.98×). Packed RSP tiles transfer 512 bytes versus 2 KiB for the widened-INT8 tiles. That is one quarter of the current RSP tile payload and half the bytes of compact INT8 source weights. The current scalar decoder is the leading suspected cause of the slowdown, but decode cost has not yet been isolated. The CPU packed path is about 1.8× slower than CPU INT8. Per-row/group scales, activation requantization, SwiGLU, and complete-block timing remain unmeasured.

The 8K INT4 head's total is 10,775,551 guest ticks (229.878 ms) over 32 commands. A full-head INT8 ratio is intentionally not reported: the earlier INT8 head uses one command, while the packed head is segmented to respect the RSP wait bound. A fair head comparison requires an equivalently segmented INT8 capture.

GPT-6.1 Sol reviewed this result distillation and recommends one bounded vector-based nibble-decoder experiment before implementing the full block. Hold tile dimensions, activation format, accumulation, and dispatch fixed; measure both data-resident decode+dot and complete invocation. Check all nibble values, mixed-sign/cancellation patterns, boundary columns, DMEM use, and peak RDRAM. Use in-place backward expansion only once as fallback if vector register unpacking proves awkward, then proceed to scales and the complete FFN instead of open-ended tuning.

### Next evidence

1. Implement and measure the bounded vector-decoder experiment on projection, FFN expansion/contraction, and an equivalently segmented head comparison.
2. Add per-row scales, then group64 and group32 with the integer arithmetic contract held fixed; separately measure numerical error against an unquantized miniature.
3. Build the full width-128 SwiGLU block with scale epilogues, activation, product, requantization, intermediate movement, down projection, and output consumption.
4. Run on physical N64+Expansion Pak+SummerCart64 if the hardware is available; do not translate emulator counters to console speed.

## 2026-09-30 — packed INT4 decoder gate closed (initial matched-shape capture)

The bounded decoder comparison is complete. The retained RSP candidate still extracts each raw four-bit value through GPR operations and eight `mtc2` lane writes, then sign-extends in vector registers using `VOR`, `VLT`, and `VMRG`. Raw nibble `x` maps to signed `x` for `x<8` and `x-16` otherwise; the implementation uses `x | 0xfff0` for the negative branch. VCO is cleared at command entry. The packed tile remains in the existing weight scratch. Vector multiply pseudo-ops such as `vsll8`/`vsra8` were rejected because the macro expansions use multiply instructions that overwrite the accumulator. Backward in-place expansion was correct but slower in Ares. No further decoder tuning is planned at this gate.

Initial clean capture used to close the decoder gate: [raw Ares v148 log](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-vor-select-final-8m-2026-09-30.log), [derived medians and provenance](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-vor-select-final-8m-2026-09-30.md). Native macOS/arm64, libdragon `e356bf3`, GCC 16.2.0, 8 MiB RDRAM with Expansion Pak. ROM SHA-256: `4b2b8ab4afe270e7da02191dc95f5fc8855c8edc6fab531326694433007562dc`; log SHA-256: `ca4b3ec100c3a765aa9035f05d8e53c87c4f53225409ef8aecd78c4c7e7df2f3`. The completion marker is present; no cache/memory warnings; all 30 shape/pattern correctness records show zero mismatches against the int64 oracle. This capture's INT4 head has 32 commands; its INT8 head has one command, so the head ratio below is not comparable and is superseded by the corrected capture recorded next.

Five-sample medians for the five common-shape packed INT4 RSP invocations versus same-run widened-INT8 RSP invocations in this capture are 25,021 vs 11,794 ticks (64×64, 2.12×), 260,891 vs 96,020 (384×128, 2.72×), 347,361 vs 127,233 (512×128, 2.73×), 324,856 vs 106,795 (128×512, 3.04×), and 331,985 vs 113,202 (256×256, 2.93×). The 10,591,764 vs 3,542,645 tick head values are preserved as timings but should not be ratioed: INT4 uses 32 commands while INT8 uses one in this capture. For those five common shapes, INT4 moves half the INT8 source-weight bytes but takes 2.12–3.04× as many Ares guest ticks. These are emulator counters, not physical N64 timings.

On separate 4 MiB captures, the VOR/VLT/VMRG candidate had 1.4–1.8% lower medians on shared shapes than the initial scalar decoder. Treat that small difference as suggestive only, not a paired same-run result or a silicon speedup. The final data image is 3,712/4,096 bytes, leaving 384 bytes; it adds 32 bytes of vector constants to the earlier 3,680-byte layout. This is a hard workspace constraint, not 384 bytes assumed available for scales.

GPT-6.1 Sol first reviewed the focused result distillation and recommended closing the decoder search, retaining this correct candidate provisionally, and keeping widened INT8 as the performance control. A subsequent GPT-6.1 Sol Medium review recommends FP32 per-row weight scales in RDRAM plus a CPU COP1 epilogue as the first reference gate, with fixed-point/RSP epilogue only if measured CPU cost justifies it. This isolates the scale/activation contract before the intermediate format is selected. Use round-to-nearest, ties-to-even; for all-zero weight rows choose `s_w=1` and all-zero quantized weights so the contribution is zero and output is bias. Check integer dots against int64 exactly; separately compare FP32 conversion, `dot*s_w*s_x`, and bias to a higher-precision reference. The tested K≤512 dot bounds remain below the 2^24 precision limit for int32-to-FP32 conversion.

For a possible fixed-point RSP follow-up, Sol proposes one existing row tile and shared int16 output scale `s_y`, a positive signed-int16 multiplier `m/2^r`, full int32 dot multiplication via signed-high/unsigned-low 16-bit limbs, explicit ties-to-even for negative values, and saturation only after rounding. Reject scale/bias encodings that could overflow; report encoding error separately from quantization error. Eight rows of multipliers, shifts, and 64-bit bias containers consume 96 B before alignment, within the 384 B theoretical remainder only if linked DMEM and scratch lifetimes confirm it. Compare identical consumed outputs and include metadata transfer/coherency in timing. The SGI [RSP Programmer's Guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf) specifies signed 16×16 vector products and a 48-bit accumulator; the NEC [VR4300 User Manual](https://hack64.net/docs/VR43XX.pdf) describes its COP1 FPU sharing execution hardware with integer operations. These capabilities guide the experiment but do not predict Ares or silicon timing.

The microblock still needs explicit intermediate activation format, SiLU approximation, gate multiplication, and down-projection requantization. Compare each stage to an independent integer reference, and compare complete-block error separately against floating point. Time complete output consumption with handoffs, coherency, intermediate movement, and synchronization; include peak RDRAM and updated DMEM. The Sol recommendation does not select quantization quality, architecture, or physical performance.

### Next evidence

1. Implement the FP32 per-row reference and CPU COP1 epilogue with explicit scale, ties-to-even, all-zero-row, activation-scale, and bias semantics; retain INT8 as the matched performance control.
2. Check the int32 dot exactly, then measure FP32 dequantization and output consumption separately from complete-block quantization error.
3. Build the width-128 SwiGLU block after choosing its activation, SiLU, multiply, and requantization contract; track timing, DMEM, and peak RDRAM.
4. Consider fixed-point/RSP epilogue or group64/group32 only if per-row measurements justify their added complexity.
5. Run physical N64+Expansion Pak+SummerCart64 calibration if available; otherwise keep results explicitly marked Ares.
6. Use complete-block costs and matched miniature model evidence to refine the shortlist, still without choosing architecture/runtime prematurely.

## 2026-09-30 — corrected matched-head capture and GPT-6.1 Sol Medium review

The initial nominal final capture above had unequal head command schedules. The corrected native macOS/arm64 Ares v148 capture rebuilds and runs both 8K×256 heads as 32 commands of 256 rows. It reports 30 INT4 shape/pattern correctness records with zero mismatches, a completion marker, zero Ares warnings, and 8 MiB RDRAM with Expansion Pak. ROM SHA-256: `d2ecf44b2568063a983d7f17fc58a6428de130702afcdd7e11f3e0d67f25585f`; log SHA-256: `5ff507dd2529655880c1a71ce8d2692ee18e052e7009704790bf355992e073a3`. See the [corrected raw capture](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log) and [derived report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.md).

Corrected five-sample medians are 24,997 vs 12,005 ticks for projection64 (2.08×), 260,887 vs 96,292 for QKV (2.71×), 347,316 vs 127,473 for FFN expansion (2.72×), 324,834 vs 107,010 for FFN contraction (3.04×), 331,996 vs 113,442 for projection256 (2.93×), and 10,591,890 vs 3,569,797 for the matched 8K head (2.97×). Across all six shapes, packed INT4 remains 2.08–3.04× slower under Ares than the widened-INT8 control. GPT-6.1 Sol Medium reviewed the correction and found that it does not change the gate: close decoder tuning, retain the validated candidate provisionally, keep INT8 as the performance control, and proceed to per-row scaling and the complete block. This remains emulator evidence only.

The updated scale review confirms per-row FP32 scales in RDRAM plus a CPU COP1 epilogue as the first reference. Use symmetric weights with `s_w=max(abs(row))/7`, round-to-nearest ties-to-even, and clamp quantized weights to −7…7 while retaining −8 in raw-kernel fixtures. Specify activation quantization/range and all-zero behavior; define the FP32 operation order and compiler contraction policy. Include activation prep, ownership transition, scales/bias, epilogue, and consumption of every output in end-to-end timing. A focused expansion/contraction pair should report exact int64 dot correctness separately from FP32 arithmetic and quantization error. The review also found the RSP GEMV command constructors accepted row counts not divisible by their tile size; both INT4 and INT8 constructors now reject such shapes. Before adding more fixtures, preserve those tile contracts or explicitly pad and trim.

No immediate step needs Astra. A higher-reasoning review would be useful if measured CPU epilogue cost justifies fixed-point/RSP fusion, especially to independently prove limb multiplication, bounds, negative ties-to-even, saturation, and DMEM lifetimes. Astra may also help when the architecture choice must reconcile conflicting matched-quality, memory, emulator, and physical hardware results; it cannot substitute for those measurements.

## 2026-09-30 — FP32 per-row scale GEMV reference

Implemented the first scaled quantized-linear reference on the two width-128 FFN shapes. INT4 uses symmetric per-row s_w=max_abs/7, clamps to [-7,7], and rounds nearest with ties to even; all-zero rows use s_w=1 and zero quantized weights. INT8 uses per-row max_abs/127 and the same RNE rule. The synthetic common activation scale is 1/128 with inputs chosen exactly on that grid, so this isolates weight quantization; production activation calibration remains open. The CPU epilogue executes (float(dot)*s_w)*s_x+bias, stores FP32 output, and hashes every output within the timed interval.

The first [Ares v148 report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-scaled-row-rne-check-8m-2026-09-30.md), [raw log](../benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-rne-check-2026-09-30.log), and [preserved ROM](../benchmarks/n64/results/tensor64-bench-scaled-row-rne-check-8m-2026-09-30.z64) are native macOS/arm64 and use 8 MiB RDRAM with Expansion Pak. ROM SHA-256: 1405af9d9cf9981cf20f4b0517fd5faf42af6f981deffcd7e6b8e4eec397626c; log SHA-256: eb116a80674149d014275ed77926020c2480c8d24120efd31436374cad181ebb. The run completed with zero Ares warnings and 10 shape/sample correctness records. That first timing combined the FP32 epilogue with the FNV output scan; the component-separated recapture below supersedes it for epilogue interpretation.

In that first timing schema, the 512×128 expansion medians were 923,131 ticks CPU packed INT4, 387,365 RSP INT4, and 165,183 RSP INT8 (2.35× RSP ratio); its combined FP32 epilogue and output-consumption interval was 30,384 ticks (0.648 ms). For 128×512 contraction, the medians were 918,827, 359,228, and 141,157 ticks (2.54× ratio); the combined interval was 5,943 ticks (0.127 ms). These values are retained as the initial run record. Because the interval included output hashing, use the component-separated recapture below for epilogue-cost decisions.

CPU INT4, RSP INT4, and RSP INT8 dots match their independent int64 references with zero mismatches; CPU/RSP INT4 output checksums match for all samples. Eight explicit positive/negative ties-to-even cases pass. FP32 arithmetic error rounds to 0.000000–0.000001 output units at six decimal places. Maximum synthetic weight-quantization error is 2.630859 / 1.626953 output units for INT4 and 0.146561 / 0.114927 for INT8 on expansion/contraction. These deterministic fixture errors are not model-quality evidence. The INT4 fixture includes 5 / 2 all-zero rows in the two shapes; ties are exercised in the weight quantizer. INT4 resident weights/scales use 32,768/2,048 B for expansion and 32,768/512 B for contraction. The INT8 control's 65,536-B source weights expand to 131,072 B for the current RSP path, in addition to FP32 row scales.

### Component-separated timing recapture

The revised [report](../benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-scaled-row-components-8m-2026-09-30.md), [raw log](../benchmarks/n64/results/ares-v148-native-macos-arm64-scaled-row-components-2026-09-30.log), and [ROM](../benchmarks/n64/results/tensor64-bench-scaled-row-components-8m-2026-09-30.z64) use native macOS/arm64 Ares v148, 8 MiB RDRAM, and Expansion Pak. ROM SHA-256: `ac69daef443ae615b4ef6e1f9868c51ddd12b5a6e2525ee0b01a5c5d56b05c62`; log SHA-256: `b8184035ae42269a4104f7de50145773437992983631cd5ec856693aa261e136`. The capture has a DONE marker, zero warnings, zero integer mismatches, matching CPU/RSP INT4 output checksums, and zero mismatches over eight signed ties-to-even cases.

RSP INT4/RSP INT8 complete-path medians are 390,775/168,579 ticks for 512×128 expansion (2.32×) and 359,445/141,730 for 128×512 contraction (2.54×). Timed INT4 scale/bias epilogue loops are 20,669 and 3,388 ticks; FNV output scans are 12,784 and 2,688; cache-alias invalidation calls are 608 and 204. The epilogue loop includes dot, scale, and bias loads, conversion, arithmetic, and output stores. The dot arrays use `malloc_uncached`; RSP writes them and the CPU consumes them through uncached aliases. Consequently, the measured invalidations of their cached aliases are not evidence of necessary deployed handoff work. Removing the epilogue loops at zero replacement cost would imply at most 1.056×/1.010× isolated-path speedups, before any replacement overhead, not a measured full-block gain.

The synthetic row scales are powers of two and activations lie on the 1/128 grid. Thus the observed small FP32 error is fixture-specific and should not be generalized to arbitrary learned scales. Keep FP32 epilogues in the first complete-block reference; judge fixed-point/RSP fusion only from net cost in that block. GPT-6.1 Sol Medium agrees; no Astra review is warranted now. It would become useful for a fixed-point limb/bounds proof or final synthesis if model quality, memory, and physical hardware data conflict.

The GPT-6.1 Sol Medium reviews agree the scale reference is the right next baseline and the corrected head capture does not change the decoder gate. One review caught that both INT8 and INT4 RSP command constructors accepted unsupported row counts that could be truncated or underflowed by the RSP tile loop; both now reject counts not divisible by the K-dependent tile size. This protects later partial-shape fixtures.

### Next evidence

1. Define and implement the full width-128 SwiGLU block, including activation storage, SiLU approximation, gate product, down-projection scales/requantization, and complete output consumption.
2. Compare matched complete-block INT4/INT8 timings with handoffs, coherency, staging, resident weight formats, actual peak RDRAM, and final DMEM layout.
3. Re-evaluate group64/group32 or fixed-point RSP epilogue only if full-block or matched-miniature evidence justifies them.
4. Keep architecture selection open until matched miniatures and physical N64+SC64 data can distinguish the candidates. GPT-6.1 Sol Medium is the review tier now; Astra/higher reasoning could help at fixed-point limb/bounds proof or at final synthesis if measured quality, memory, and hardware results conflict.

## 2026-09-30 — complete width-128 SwiGLU reference captured

Rebuilt the native macOS/arm64 libdragon benchmark ROM after tightening the recorded FP32 operation order to `sigmoid_f32=1/(1+expf(-gate))`, `silu_f32=gate*sigmoid_f32`, and `product_f32=silu_f32*up_f32`. The same ROM was run in Ares v148 with 8 MiB RDRAM + Expansion Pak and with 4 MiB base RDRAM. Both logs have a DONE marker, zero Ares warnings, 10 gate/up/down correctness records with zero int64-oracle mismatches, and zero mismatches in eight explicit signed ties-to-even cases. The ROM SHA-256 is `961b9393b1e1eb8e4365d14cf7b45c40e0640ef6deee111209aaec26f5344d84`; the 8 MiB log SHA-256 is `a47cbb4e205d38ae18ac455d3f538481abd0635bb5d6ae9a6ce0b08ba0a5c0e4`; the 4 MiB log SHA-256 is `8c19b550a6df1594e703e49aefd2de27030ba838062e82ef188cdd4d2f633f50`. See the [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-8m-2026-09-30.md), [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.md), and the preserved [ROM](../benchmarks/n64/results/tensor64-bench-swiglu-width128-semantics-final-8m-2026-09-30.z64).

Five-sample medians for the complete width-128 → hidden-512 → width-128 block are 1,217,017 ticks (25.963 ms) for RSP INT4 and 558,846 ticks (11.922 ms) for widened-INT8 RSP at 8 MiB, a 2.18× ratio. At 4 MiB they are 1,217,038 and 558,730 ticks, also 2.18×. This interval includes input preparation, three RSP submissions and waits, three CPU FP32 epilogues, SiLU/product, intermediate max and INT8 requantization, and final output consumption. One-time weight generation/packing and command construction are reported separately. The fixture runs in Ares at 4 MiB, but this is not evidence that a deployed model fits physical base RDRAM.

The three scale/bias FP32 epilogue loops account for 4.31% of the 8 MiB INT4 path and 9.65% of the widened-INT8 path. Their zero-cost removal ceilings are 1.045× and 1.107×. SiLU/product plus max/requantization costs another 10.90%/23.92%; removing it and the epilogues at zero cost would cap speedups at 1.179×/1.505×. These measured boundaries do not predict accelerator gains. Keep the CPU FP32 path as the numerical reference and do not build fixed-point fusion absent representative quality evidence and a meaningful net cost target.

The fixture caveats are material: source weights are integer steps divided by 127 then multiplied by a row peak, which makes INT8 reconstruction nearly exact by construction; the five inputs are related grid-aligned cases plus a zero-input case; biases yield nonzero hidden state on that last input; no intermediate ties, clipping, or zero vectors occurred. The report keeps dot exactness, FP32 arithmetic, stagewise synthetic quantization, and total output comparisons distinct. It also separates one-format payload estimates from the benchmark's simultaneous allocation of both formats and working buffers.

### Next evidence

1. Use trained miniature weights and recorded activation traces; run repeated INT4 and INT8 comparisons on identical inputs.
2. Add explicit intermediate tie, clipping, zero-vector, and range-boundary fixtures, and measure resident one-format memory plus true peak RDRAM.
3. Profile projection/unpack costs. Consider groupwise scales or fixed-point only if representative quality and measured full-boundary costs justify them.
4. Run the same ROM on physical N64+Expansion Pak+SummerCart64 if available; keep Ares results distinct.
5. Keep the architecture/runtime shortlist open until matched-miniature quality and physical calibration support a choice.

## 2026-09-30 — matched miniature comparison completed

Prepared the pinned Salesforce WikiText-103 raw dataset on native macOS/arm64, trained a train-only 8K byte-level BPE, and verified exact decode and UTF-8 byte totals across train/validation/test. Trained dense GQA and short-convolution/periodic-GQA miniatures for three fresh paired seeds (42, 43, 44), 4,883 steps and 10,000,384 presented tokens per run. All pairs used the same saved PCG64 token-start schedule within seed. Test was evaluated only after all final checkpoints and validation histories existed.

Hybrid wins each validation pair by 0.04759–0.08470 nats/token; the mean paired gain is 0.06960 nats/token (sample SD 0.01950). On test, each pair also favors hybrid by 0.05320–0.08693 nats/token, mean 0.07159 (sample SD 0.01707). The hybrid has 3.47% more total parameters, 7.57% more non-embedding parameters, and 22.74% more mixer parameters; its context-128 FP16 KV+conv state estimate is 67,584 B versus 196,608 B dense. GPT-6.1 Sol Medium recommends advancing this configuration provisionally for quantization and N64 feasibility, retaining dense as a control. Three pairs on one short-context WikiText setup do not establish a general architecture claim or physical feasibility.

Full per-seed losses, schedule and checkpoint hashes, data/tokenizer provenance, and source revisions are in the [matched-miniature results report](PHASE0_MINIATURE_RESULTS.md) and [machine-readable record](research/miniature-results-2026-09-30.json). Next: quantify INT4/INT8 retention on the same checkpoints, compare one-format memory and matched deployment costs, feed representative activations into RSP fixtures, then seek physical N64+SummerCart64 calibration. Keep architecture/runtime selection open until these gates are addressed.

## 2026-09-30 — fixed per-row INT8/INT4 retention completed

Ran the frozen weight-only quantizer on all six final checkpoints, validation first and held-out test second with no test tuning. It quantizes rank-2 tensors per output row, leaves RMSNorm vectors and FP32 row scales unquantized, uses symmetric `[-127,127]` INT8 or `[-7,7]` INT4, max-absolute scaling, and ties-to-even. Evaluation dequantizes weights and uses FP32 MLX compute; these are retention and payload estimates, not integer inference or N64 costs. The [miniature results report](PHASE0_MINIATURE_RESULTS.md) contains summary tables; [machine-readable quantization results](research/miniature-quantization-results-2026-09-30.json) records all six seeds on both splits and raw quantization accounting.

On test, dense mean NLL is 4.525411 FP32, 4.525463 INT8, and 4.565427 INT4; hybrid is 4.453822, 4.453914, and 4.495156. Same-checkpoint INT4 adds about 0.0400 nats/token to dense and 0.0413 to hybrid; INT8 adds under 0.0001 mean nats/token. The paired dense-minus-hybrid mean test gap is +0.071589 FP32, +0.071549 INT8, and +0.070272 INT4, with every seed pair retaining the hybrid lead. The hybrid INT4 payload estimate is 1,068,544 B versus 1,030,656 B dense; INT8 is 2,068,480 B versus 1,997,312 B. Estimates include per-row byte alignment, FP32 scales, and FP32 norm vectors but omit runtime and state memory.

GPT-6.1 Sol Medium reviewed the distillation and recommends advancing the hybrid provisionally to packed-weight N64 feasibility while retaining dense as control. The quantized quality result does not remove the unequal-parameter, three-seed, single-corpus limitations, nor does it establish total memory or execution cost. Sol found no need for Astra at this gate; the next decision needs implementation and hardware evidence.

### Next evidence

1. Feed representative miniature activation traces through packed INT4/INT8 fixtures; check exact integer dots and compare complete block output to the ordered FP32 reference.
2. Measure one-format resident memory and complete-block cost including scale handling, intermediate movement, scratch, code, and intended staging.
3. Calibrate on physical N64+Expansion Pak+SummerCart64 if available; retain Ares as screening evidence only and keep architecture/runtime selection open.

## 2026-09-30 — generated qualitative samples and narrowed the first integration path

Generated matched 100-token, top-k samples from the existing seed-42 full-budget dense and hybrid checkpoints using 3-, 8-, and 16-word prompts. They encode to 4, 13, and 18 tokens with the miniature BPE, so prompt plus output fits within its 128-token context. The outputs are mostly incoherent WikiText-style fragments with repetition and corpus markup; they demonstrate that validation/test NLL is not the same as useful assistant behavior. Full examples and checkpoint/tokenizer hashes are in the [sample report](PHASE0_GENERATED_SAMPLES.md). Added reproducible sample generation to the training workflow: each new run records samples at initialization, every 1,000 steps, and the final step, with fixed prompts and logged decoding settings. These are host MLX samples and not N64 runtime evidence.

The user set an approximate target of one token per 10 seconds, wants faster/smaller and slower/larger options eventually, and asked to focus on one path first. GPT-6.1 Sol Medium reviewed the distilled experiment and hardware evidence. It recommends using the short-convolution + periodic-GQA seed-42 checkpoint as a **provisional integration path**, not a final architecture, with INT8 as the initial runtime/reference format if memory fits. The current synthetic INT4 complete block is 2.18× slower than widened INT8 in Ares; only the host model has been evaluated for trained-weight quantization quality. No whole decoder, target model memory, or physical N64 throughput has yet been measured. Astra is not needed for this gate.

The next end-to-end milestone is an N64 application in Ares that accepts the 3-, 8-, and 16-word prompts and produces 100 tokens, recording per-token ticks, peak memory, output, and comparison with the host quantized reference. At the user's approximate 10-seconds-per-token target, 100 generated tokens imply about 16 minutes 40 seconds, plus prompt prefill. Use that as a working budget, not a validated claim. Once the path runs, decide whether to spend the next effort on model training, vocabulary/model sizing, or runtime optimization before introducing multiple size tiers.

## 2026-10-01 — cartridge storage and network paths for KV state

Current libdragon documentation exposes direct read/write filesystem access using the `sd:/` path on both SummerCart64 and EverDrive-64 X7 (`DEBUG_FEATURE_FILE_SD`). SummerCart64 also has documented 64 MiB SDRAM, writable from the N64 side when `ROM_WRITE_ENABLE` is set, plus SD access through the cartridge protocol. The SC64 documentation quotes ~23.8 MiB/s peak for SD/USB and specifies that N64 and PC cannot access the SD interface simultaneously. These are capability/specification facts, not measured Tensor64 latency or safe whole-model memory layout. Sources: [libdragon debug/filesystem API](https://libdragon.dev/ref/debug_8h.html), [SC64 features](https://summercart64.dev/features.html), [SC64 ROM-write configuration](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/04_config_options.md), and [SC64 USB/SD protocol](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/docs/03_usb_interface.md).

At context 118 the miniature's shape-derived FP16 KV footprints are 62,464 B for the hybrid and 181,248 B for dense GQA. Ideal full-cache SD reads at the SC64's quoted peak would take ~2.5 ms and ~7.3 ms respectively, before the N64 command path, copies, filesystem overhead, or actual card latency. This keeps RDRAM as the simplest active-KV candidate if the complete application fits; SC64 SDRAM is a plausible volatile spill/window; SD is a candidate for bulk model files or coarse state transfers. Full attention revisits prior KV each token, so an external cache needs replay of the real per-layer read schedule, not an append-only write test.

The N64 has no built-in Ethernet or Wi-Fi. Homebrew project [n64net](https://github.com/rgloria/n64net) demonstrates TCP sockets over SC64 USB with a computer running a network bridge. It reports ~18.7 KiB/s measured on a ModRetro M64, and explicitly requires a host; those throughput numbers are not original-N64 measurements. The historical 64DD Randnet modem was 28.8 kbit/s dial-up, too slow to serve as a practical model-state link. No network route changes the local-inference storage plan.

GPT-6.1 Sol Medium reviewed the evidence distillation and recommended keeping the active KV cache in RDRAM when it fits, considering SC64 SDRAM only as a measured spill/window, using SD for bulk or coarse transfers, and treating tethered USB as development/remote access. It called out unresolved usable-space, latency, DMA, and ROM-coexistence constraints. Astra is not needed for this bounded storage question; a small physical access-pattern benchmark is the missing evidence.

## 2026-10-01 — sparse expert accounting added to the cost calculator

The calculator now has a MobileMoE-S source-card profile because its repository config is gated. It stores all 60 routed FFNs for total-size accounting, counts the selected top four FFNs per layer for active work and weight reads, includes the shared FFN and tied vocabulary output, and leaves router weights FP32 per the paper's QAT recipe. The matrix formula yields 1,263,341,568 total and 272,437,248 active parameters; the checkpoint reports 1,263,374,256 stored parameters and the card rounds active parameters to 272M. At the default INT4/group-32/two-byte scale assumption and context 128, modeled storage is 713.8 MB total, active weight reads are 156.4 MB/token, and the FP16 KV cache is 2.5 MiB. The first-report values 632 MB total / 136 MB active are ideal 4-bit payloads with scale metadata omitted.

The 10-second/token project target would require 15.6 MB/s just for those modeled active weights if each is fetched externally once per token with no weight cache. This is a conditional screening threshold, not a promise that SC64 SD/USB can deliver it; compute, reads, and synchronization share the token budget and may or may not overlap. Always-active matrices account for 116.601 MB/token, including a 55.407 MB output table; selected expert FFNs add 39.813 MB/token. The calculator's MAC proxy is 276.37M/token including context-128 attention, or 27.64M MAC/s over the same ten-second budget before other compute. Its MoE QAT byte estimate also aligns with the official card's ~0.71 GB packaged file size and the pinned safetensors dtype counts. The published model is only a source-scale architecture reference. The calculator does not model routing dispatch, expert-page ordering, a hot-expert cache, DMA overlap, activation traffic, or physical transfer timing. Keep the N64 MoE candidate drastically smaller and compare it to dense only through a matched miniature plus access-pattern measurements. The formula and limitations are documented in [`MODEL_COST_CALCULATOR.md`](research/MODEL_COST_CALCULATOR.md).

### Next evidence

1. Continue the provisional hybrid's complete N64 integration path before broadening the model search.
2. If tiny MoE remains on the shortlist, add a capacity-matched trained miniature and test routed expert access against contiguous dense-layer prefetch.
3. Use physical SC64 or an explicitly bounded emulator model for transfer claims; neither the source model nor Ares ROM reads validate the 15.6 MB/s threshold.

## 2026-10-01 — Qwen3.5 text-path cost decomposition corrected

Added the pinned Qwen3.5-0.8B-Base text config to the calculator using the official Transformers implementation for its Gated DeltaNet projections and gated full-attention dimensions. The text-only matrix estimate is 752,336,896 parameters against 752,393,024 published text parameters (the full snapshot also contains a vision tower and MTP head). At context 128, the mathematical minimum state is 18 MiB FP32 recurrent state, 0.63 MiB BF16 convolution history, and 1.50 MiB BF16 KV. The current Transformers cache allocates a kernel-sized 0.84 MiB convolution buffer, for 20.34 MiB total state versus the 20.13 MiB minimum; its state-update cost is used where the implementation buffer size is known. At default INT4/group-32/two-byte scales, full source-shape weights are 423.38 MB and modeled traffic is 464.49 MB/token; this remains a size/cost screen, not an N64 speed estimate.

The formula exposes an attribution correction to the first report: full gated attention is ≈44.0M matrices, including the output projection; Gated DeltaNet projections plus depthwise convolution are ≈189.8M. An earlier split placed the 12.6M full-attention output projection under the DeltaNet total. The overall text-stack estimate was already close, but the component breakdown is now corrected in [`PHASE0_FIRST_REPORT.md`](PHASE0_FIRST_REPORT.md). These source-sized weights and recurrent state remain infeasible as a direct N64 deployment target; only a separately trained and measured smaller descendant is relevant.

Sol Medium's review confirmed the parameter and state formulas, and noted the distinction between the `kernel_size - 1` mathematical history and the Transformers cache buffer allocated at `kernel_size`. The difference is 0.21 MiB for this source shape and does not change the architecture screen. The calculator now reports both values and uses the implementation buffer in Qwen3.5 state-update traffic. This does not model all Gated DeltaNet arithmetic or validate a target-side kernel.

## 2026-10-01 — model-trace cache fix and clean 4/8 MiB captures

The pre-fix model-trace ROM passed `malloc_uncached` destinations into libdragon `dfs_read`. Its 8 MiB Ares report showed 257 unusual cache-operation warnings; libdragon issue [#814](https://github.com/DragonMinded/libdragon/issues/814) documents this uncached-destination pattern as unsafe. The benchmark now reads into cached scratch buffers and copies packed INT4 bytes into uncached RSP storage, with the copy interval reported separately. The rebuilt ROM and exact trace asset are preserved as [`tensor64-bench-miniature-traces-2026-10-01.z64`](../benchmarks/n64/results/tensor64-bench-miniature-traces-2026-10-01.z64) and [`tensor64-miniature-traces-2026-10-01.bin`](../benchmarks/n64/results/tensor64-miniature-traces-2026-10-01.bin); their SHA-256 values are in the reports.

After confirming the installed Ares v148 CLI supports per-run `--setting name=value` overrides, launched with `Input/Defocus=Block` plus an explicit Expansion Pak setting. This let the guest run unattended while the desktop was locked; no saved Ares preference was changed. Both maps completed all 1,152 expected trace records and read all 6,839,040 trace bytes, with zero dot mismatches and zero Ares cache/memory warnings. The [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-traces-4m-post-fix-2026-10-01.md) and [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-traces-8m-post-fix-2026-10-01.md) include raw-log hashes, ROM/asset hashes, exact commands, CP0-counter tables, and staged ROM-read/copy/expansion costs. Per-format block medians differ by less than 0.02% between the two RDRAM maps. They are Ares guest-time measurements of the three SwiGLU FFN projections and boundary only, not attention, token generation, whole-model residency, or physical hardware throughput.

The earlier roughly 13 GiB Ares memory spike was not reproduced; both clean runs stayed around 270–281 MiB process RSS. Its original cause remains uncharacterized. The old pre-fix logs and report remain labeled diagnostic-only. The next capture adds deterministic quantization edge fixtures; after that, measure one-format resident memory and build the first prompt-to-token hybrid decoder with dense GQA control, then calibrate physical N64+Expansion Pak+SummerCart64 if available. No architecture or runtime is selected from these FFN-only traces.

## 2026-10-01 — quantization edge fixtures pass on both Ares memory maps

The native macOS/arm64 libdragon ROM factors a shared symmetric INT8 quantizer and now runs deterministic checks before opening the model-trace asset. Twenty scale-1 inputs exercise signed ties-to-even, even/odd tie parity, the `fraction > 0.5` branch, `[-127,127]` boundaries, and post-round saturation. The exact expected sequence matches: 11 ties, four clamps, and zero mismatches. A dynamic-scale vector `[-254,-5,0,5,254]` selects scale 2 and produces `[-127,-2,0,2,127]`, with two ties and no clamp; an all-zero vector (including negative zero) selects fallback scale 1 and emits all-zero INT8 and INT16 results.

The [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-4m-2026-10-01.md) and [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-miniature-edge-fixtures-8m-2026-10-01.md) use the same [rebuilt ROM](../benchmarks/n64/results/tensor64-bench-miniature-edge-fixtures-2026-10-01.z64) and trace asset. Each run passes every fixture, completes 1,152 FFN records, reads all 6,839,040 trace bytes, has zero dot mismatches, and reports no Ares warnings. Per-format medians remain within 0.02% between the two RDRAM maps. The timing remains FFN-only Ares guest-counter data; it is not physical throughput or decoder latency.

GPT-6.1 Sol Medium reviewed the fixture design. Its review added explicit `±0.75` cases to cover both sides of the rounding branch and recommended a dynamic scale-2 input; these additions are now present and pass on-device. The finite, bounded reference cases do not prove behavior for NaN, infinity, or extremely small scales. The next gate is exporting the frozen hybrid checkpoint in one deployment format and measuring actual resident memory before implementing the prompt-to-token path. No architecture or runtime is selected.

## 2026-10-01 — hybrid INT8 pack and planned resident-buffer gate

Added `experiments/miniature/export_n64_model.py` and exported the frozen short-convolution + periodic-GQA seed-42 checkpoint as a deterministic v2 pack. It is 2,073,808 B: 2,000,384 INT8 codes, 61,440 FP32 per-output-row scales, 6,656 FP32 norm values, and 5,168 B of header/record/alignment overhead. The manifest binds the pack to the checkpoint, dataset manifest, tokenizer, and exporter hashes. The C loader reads directly into a 16-byte-aligned RDRAM allocation, validates all 52 expected tensors and their ranges/values, and builds pointers into that sole payload buffer.

The ROM reserves an additional 131,072 B for FP32 hybrid KV, 4,096 B for convolution history, and 45,952 B for prompt, projection/attention/FFN/logit, and RSP buffers. Total requested live pack, descriptors, state, and auxiliary space is 2,257,008 B. Ares v148 completed the loader under 4 MiB and 8 MiB RDRAM maps with no warnings. `sys_get_heap_stats` reported 761,496 B free on 4 MiB and 4,955,800 B free on 8 MiB after the reservation; allocator growth exceeded requested bytes by 136 B. Loading the 2,073,808-byte embedded ROM asset took 18.73M guest ticks (~0.400 s) and validation took ~8.79M ticks (~0.188 s). See the [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-4m-2026-10-01.md), [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-8m-2026-10-01.md), [pack](../benchmarks/n64/results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin), and [manifest](../benchmarks/n64/results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin.json).

This passes a planned allocation profile only. The actual decoder, token correctness, true application peak, cartridge I/O, and physical console timing remain unmeasured. The next gate connects the pack to an incremental hybrid decoder, compares one-step logits and output against the host INT8 reference, then exercises 3–16-word prompts and 100 output tokens within the 128-token context. Keep dense GQA as control and do not select a final architecture/runtime from these Ares memory results.

## 2026-10-01 — first fixed-prompt hybrid decoder runs under Ares

Connected the frozen hybrid INT8 v2 pack to a scalar CPU autoregressive decoder and generated 100 greedy tokens from the fixed prompt `In 1945 Japan` (3 words, 4 tokenizer tokens). The host oracle and N64 C path use the same pack and numerical contract. All 100 generated IDs match at both 4 MiB and 8 MiB RDRAM settings. Across 200 matching top-two logits, maximum absolute error after rounding N64 values to 1e-6 is 7.442993e-6. The generated continuation remains weak and repetitive; numerical/runtime agreement on this trajectory is not evidence of useful language quality.

The [4 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-4m-2026-10-01.md) records a median 18,763,038 guest ticks per incremental `decoder_step` call and 747,216 B system heap free after decode. The [8 MiB report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-8m-2026-10-01.md) records a median 18,760,046 ticks per incremental forward call and 4,941,520 B free. The timed region excludes greedy selection, logging, heap sampling, loop overhead, and other application work; it is not end-to-end token throughput. Both captures show no `uordblks` heap growth across 103 prompt/decode step-boundary samples. These counters exclude linked sections and stack, and Ares ticks are not physical N64 timing. The same ROM was run on both maps; the ROM, exact raw logs, host reference, and report generator are preserved under `benchmarks/n64/results/` and `benchmarks/n64/`.

GPT-6.1 Sol Medium reviewed the original 3-word result and agreed it closed a bounded one-prompt emulator gate against the same-pack host oracle. That review correctly called for longer prompt fixtures, separate prefill/top-two reporting, selected-step full logits, and reset/context-limit checks. The 8- and 16-word extensions, prefill/top-two reports, and selected full-logit captures are now complete. At this point in the log, state-lifecycle and context-limit checks were still open; the following lifecycle entry closes that bounded gate. Next measure full-decoder RSP projections, including transfer, quantization, dispatch, and synchronization, and run a dense-GQA control before architecture conclusions. Astra is not needed for this evidence-gathering gate.

The separate [KV-cache storage section in the decision memo](PHASE0_DECISION_MEMO.md#kv-cache-storage-options) records that libdragon supports direct SD filesystem reads/writes on SC64 and EverDrive-64 X7, while SC64 additionally exposes writable 64 MiB SDRAM and SD-sector transfer commands. For the current miniature, the planned active KV reservation is only 131,072 B FP32 at context 128 and runs resident in RDRAM; external storage is not justified until a larger model/context creates measured RDRAM pressure. The stock N64 has no built-in Ethernet or Wi-Fi. A historic 64DD Randnet modem was a dial-up phone-line accessory, not a general-purpose network interface; SC64 USB networking uses a tethered host bridge and is not a useful active-KV tier.

## 2026-10-01 — 8- and 16-word decoder fixtures pass

Extended the compile-time prompt fixture to include the fixed 8- and 16-word prompts already used by the miniature sample report. The pinned byte-BPE encodes the 3-, 8-, and 16-word prompts as 4, 13, and 18 tokens; after adding 100 outputs, all remain within the model's 128-token context (104, 113, and 118 total). At 4 MiB RDRAM, each scalar-CPU Ares run produced 100/100 IDs identical to its same-pack host reference. The 3-word run also matches at 8 MiB.

| Prompt fixture | Prefill `decoder_step` calls | Prefill forward-call ticks | Median incremental `decoder_step` ticks/call | Max top-two logit error | Max top-two margin error | 4 MiB heap free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 words / 4 tokens | 4 | 73,136,392 | 18,763,038 | 7.442993e-6 | 3.150024e-6 | 747,216 B |
| 8 words / 13 tokens | 13 | 238,253,431 | 18,846,857 | 4.748657e-6 | 3.958069e-6 | 747,184 B |
| 16 words / 18 tokens | 18 | 330,317,018 | 18,931,380 | 5.578125e-6 | 3.511597e-6 | 747,096 B |

The 3-word 8 MiB run has a 73,132,846-tick prefill, 18,760,046 median incremental forward-call ticks, and 4,941,520 B free. Prefill calls compute full vocabulary logits at each prompt position; both prefill and incremental timers exclude greedy selection and application-loop work. All captures show no `uordblks` growth across sampled forward-step boundaries, with zero Ares warnings. Heap snapshots exclude static image sections and stack; all timings are Ares guest counters and do not predict physical N64 performance. The ROM embeds fixture token IDs at build time; it does not accept arbitrary text or implement a tokenizer/UI. Reports preserve exact ROM, raw-log, host-reference, and pack hashes: [3-word 4 MiB](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-4m-2026-10-01.md), [3-word 8 MiB](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-8m-2026-10-01.md), [8-word 4 MiB](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-8word-4m-2026-10-01.md), and [16-word 4 MiB](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-16word-4m-2026-10-01.md).

Selected-step full-logit comparisons are now complete. At this stage, reset/replay and explicit context-overflow validation were the next open decoder checks; the subsequent lifecycle entry records their result. The remaining implementation measurements are full-decoder RSP projections, including activation quantization, PI/DMEM transfer, dispatch, and synchronization, plus dense GQA as a matched mixer control. The current model still generates repetitive, weak WikiText-style continuations, so these captures close only fixed-fixture numerical/runtime gates; they do not establish useful output, arbitrary prompt input, RSP benefit, architecture choice, or physical throughput.

## 2026-10-01 — selected full-logit decoder captures match

Instrumented native macOS/arm64 Ares v148 builds to emit complete vocabulary-logit vectors at generated outputs 1, 50, and 100. Each selected state covers 8,192 logits in 512 contiguous 16-value records. The host reference captured the matching decode states. GPT-6.1 Sol Medium independently checked chunk coverage, positions, token alignment, top-two IDs, and reproduced the error figures. It confirmed that each output ordinal records the logits that produced that token: the positions are 3/52/102 for the 3-word fixture, 12/61/111 for 8 words, and 17/66/116 for 16 words.

| Prompt / map | Maximum absolute error | Mean absolute error | Generated IDs | Selected top-two |
|---|---:|---:|---:|---|
| 3 words / 4 MiB | 3.81494e-6 | 5.56084e-7 | 100/100 exact | all match |
| 3 words / 8 MiB | 3.81494e-6 | 5.56084e-7 | 100/100 exact | all match |
| 8 words / 4 MiB | 9.84546e-7 | 5.40292e-8 | 100/100 exact | all match |
| 16 words / 4 MiB | 2.85615e-6 | 2.55209e-7 | 100/100 exact | all match |

Each capture compares 24,576 scalar values across its three selected vectors. The 3-word 4 MiB and 8 MiB vectors are identical. These are close numerical comparisons, not bit identity, and no absolute/relative error threshold was declared in advance. The checker enforces complete vector coverage and selected top-two agreement but does not turn the observed error into a formal tolerance gate. Before broadening the fixture suite, strengthen it to validate host-reference finite values, per-token positions/IDs, and full-vector top-two consistency. Preserve this distinction when broadening the fixture suite.

The [4 MiB 3-word report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-full-logits-3word-4m-2026-10-01.md), [8 MiB 3-word report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-full-logits-3word-8m-2026-10-01.md), [8-word report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-full-logits-8word-4m-2026-10-01.md), and [16-word report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-full-logits-16word-4m-2026-10-01.md) preserve the exact logs, ROMs, same-pack host references, hashes, and reproduction commands. Diagnostic full-vector logging is outside the timed `decoder_step` interval but changes final heap snapshots (264–272 B observed); those heap values are not production memory profiles and should not be mixed with the ordinary decoder timing captures.

This closes the selected-vector comparison for the fixed 3/8/16-word prompts only. At this point, unseen prompts, reset safety, model quality, the RSP path, and physical performance remained open. The repeated prompt/reset/replay and context-boundary exercise is recorded in the following entry. Full-decoder RSP projections, a dense-GQA control, physical console calibration, and final architecture/runtime selection remain open. Sol Medium judged Astra unnecessary for this concrete evidence gate.

## 2026-10-01 — same-runtime replay and context-boundary gate passes

Built a diagnostic lifecycle ROM around one resident hybrid INT8 runtime. It decoded prompt A (`In 1945 Japan`, 4 tokens) for 124 outputs, prompt B (`During the early years of the twentieth century,`, 13 tokens) for 115 outputs, then A again for 124 outputs. Each request exactly fills the 128-token prompt-plus-output count. All 363 generated IDs match fresh same-pack host references; the selected complete 8,192-logit vectors at output ordinals 0, 49, and 99 also match their host references within the observed values below. A1 and A2 match each other exactly in every generated ID and selected FP32 logit after the intervening B request.

Across the nine selected full vectors (73,728 scalar values), the largest observed absolute difference is 3.8149414e-6. The lifecycle checker uses a 1e-5 maximum absolute threshold, chosen after inspecting these captures; this is post-hoc evidence for this run. GPT-6.1 Sol Medium reviewed the distillation, agreed this closes the bounded same-runtime reset/replay and context-guard gate, and recommended predeclaring the same numerical criterion before the next expanded suite. The native ROM independently checked A1/A2 vector and ID equality.

An exact 128-token prompt-plus-output request succeeds. The final generated token is placed at sequence position 127, but it does not trigger another forward call there because no successor is requested. A separate isolated `decoder_step(position=127)` probe, after state reset, returned finite logits; a direct step at position 128 was rejected. A 129-token request was rejected before changing KV state, convolution state, prompt IDs, or logits, and the direct position-128 rejection left those same buffers unchanged. This does not establish host parity for a contiguous forward call at position 127. The complete [lifecycle report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-lifecycle-hybrid-seed42-3word-boundary-2026-10-01.md) includes ROM, log, host-reference hashes and reproduction commands.

This is a deterministic emulator correctness check, not a language-quality result, arbitrary-prompt test, production memory profile, or physical N64 performance measurement. Continue with full-decoder RSP projection measurements and a matched dense-GQA control; physical N64+SummerCart64 calibration, arbitrary tokenizer/UI support, and final architecture/runtime selection remain open. Astra is not needed for this bounded lifecycle gate.

## 2026-10-01 — staged RSP decoder path is slower in the unprofiled Ares pair

Added a diagnostic synchronous `rsp_i16_staged_int8` backend to the full hybrid seed-42 decoder. It quantizes activations and widens them on CPU, stages compact INT8 weights to RSP DMEM in K=128/eight-row or K=256/four-row tiles, runs the existing exact INT16 GEMV, and keeps the ordered FP32 row-scale epilogue. The comparison uses separate native macOS/arm64 Ares v148 captures of the same 3-word prompt, frozen pack, 4 MiB RDRAM configuration, and 100-token reference. Component profiling was disabled in both captures. Both paths matched all 100 host token IDs, with no Ares warnings.

The scalar CPU INT8 median is 18,784,074 guest ticks across 99 incremental `decoder_step` calls; staged RSP is 21,598,596, or 2,814,522 ticks / 15.0% slower (1.150×). These timings omit greedy selection, heap sampling, application logging, and main-loop work, and remain emulator counters. The paired reports are [CPU](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-cpu-unprofiled-hybrid-seed42-3word-4m-2026-10-01.md) and [staged RSP](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-rsp-unprofiled-hybrid-seed42-3word-4m-2026-10-01.md). Each includes the raw log and ROM hashes plus a generated-output example.

An earlier instrumented pair gave 1.262×, but its RSP clock reads were per tile while CPU timing bracketed loops. Sol Medium reviewed the unprofiled pair and confirmed that it strengthens the decision to stop treating the staged route as the preferred backend. The earlier profile indicates weight staging dominates the staged linear path, especially at the 8,192×128 readout; do not map that profiled attribution directly onto unprofiled time. Next gate: compare scalar CPU INT8, staged RSP, and a direct compact-INT8 RSP kernel on the same saved normalized activations for that full vocabulary projection. Count cache handoff, activation preparation, all DMA, dispatch, waits, and ordered FP32 epilogues; require exact integer dots against int64 and separately compare FP32 outputs. If direct RSP wins, integrate it into the full decoder before proceeding to the dense-GQA control. No physical console has been calibrated.

## 2026-10-01 — direct compact-INT8 readout leads the measured Ares routes

Added a full-decoder route that reads the 8,192×128 compact INT8 readout weights directly from RDRAM, widens rows inside RSP DMEM, and writes the 8,192 int32 dots into an uncached 32 KiB output buffer. It preserves the dynamic symmetric INT8 activation quantization and the ordered FP32 row-scale epilogue. Other projections can remain scalar CPU INT8 or use the existing staged INT8→INT16 RSP path. A one-time writeback flushes the cached immutable pack region before RSP DMA. The public `gemv_make_i8_k128_block` now checks its 8-byte physical-address alignment precondition.

With full-vector logging and component profiling disabled, two CPU-non-readout-plus-direct-readout Ares v148 captures each measured a **13,446,691-tick median** over 99 incremental `decoder_step` calls. Two scalar CPU captures measured **18,784,074** and **18,780,943** ticks, with a 0.017% difference between their medians. The direct-readout result is 28.4% lower than the CPU pair mean. A staged-non-readout-plus-direct-readout capture measured **15,782,747** ticks, 17.4% slower than direct readout with CPU non-readout projections. All routes generated 100/100 host-reference token IDs exactly for the same 3-word prompt, frozen hybrid seed-42 pack, and 4 MiB RDRAM map. The no-full-vector captures' maximum top-two absolute logit error is 7.443e-6.

The direct setup, including readout-block creation and one-time weight-region writeback, took 134,317 ticks; that cost is outside the per-step medians. The additional output buffer is 32,768 B. A separate staged-plus-direct diagnostic capture emitted three complete 8,192-logit vectors (24,576 values) and had 3.815e-6 maximum absolute error; its logged-vector timings are not used in the comparison. The direct-readout repeats share ROM SHA-256 `e66957cfaeeb4fa612e5fcd2126f500521f747362a9ea020f59fdadd7b6709db`. The CPU captures have different ROM hashes because the later build followed extraction of a shared dot helper; treat them as same-route controls across source revisions, not bit-identical binary repeats. Each report records its build and log hashes. Reports preserve raw logs and weak generated examples: [direct readout](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-readout-only-direct-i8-readout-hybrid-seed42-3word-4m-2026-10-01.md), [direct-readout repeat](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-readout-only-direct-i8-readout-repeat1-hybrid-seed42-3word-4m-2026-10-01.md), [CPU repeat](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-cpu-repeat1-hybrid-seed42-3word-4m-2026-10-01.md), and [staged plus direct](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-staged-nonreadout-direct-readout-hybrid-seed42-3word-4m-2026-10-01.md).

Advance direct readout with CPU non-readout projections as the leading measured Ares candidate; keep scalar CPU as the reference and leave staged non-readout RSP off. This is not evidence of physical console speedup or a final runtime choice. The next technical gate is the matched dense-GQA control followed by physical N64+SummerCart64 calibration. Sol Medium agreed with this bounded choice; Astra is not expected to resolve the remaining empirical controls.

## 2026-10-01 — direct-readout exact-dot and lifecycle gates pass

Built a separate diagnostic ROM with direct INT8 RSP readout, CPU INT8 non-readout projections, full-vector logging, A→B→A lifecycle, and a direct-kernel edge fixture. The fixture checks 16 weight rows across 8 signed-INT8 activation scenarios: 128 row/scenario comparisons per run, repeated three times (384 total). It spans two eight-row RSP tiles; the second tile rotates columns by 13. Row patterns include signed extremes, alternating and split-sign values, endpoint impulses, all-zero weights, and a deterministic mixed row. Activation patterns include constant and alternating extremes, a deterministic nonperiodic vector, and interior impulses at columns 47 and 83. The 16 RSP outputs are offset by 8 int32 slots in a guarded 384-element buffer; pre/post canaries stayed unchanged. Every result matched an independent scalar INT64 computation on the N64 CPU. All three fixture records passed with maximum absolute dot 2,097,152.

The same loaded direct-readout runtime decoded prompt A (4 tokens, 124 outputs), B (13 tokens, 115 outputs), then A again, exactly filling each 128-token request. All 363 output IDs matched the fresh host references. Each trial compared 24,576 logits across ordinals 0, 49, and 99; the maximum absolute error was 3.8149414e-6 and all selected top-two IDs matched. A1 and A2 matched each other exactly across IDs and all selected vectors. The explicit final-position probe returned finite logits at 127 and rejected 128; an over-limit request and direct position-128 rejection left checked state/output buffers unchanged. Ares emitted zero warnings. This closes the bounded candidate gate, not general kernel correctness: the fixture is finite, its exact-dot checks cover two tiles rather than the full 1,024-tile vocabulary head or all public API shapes and alignments, it does not separately check FP32 activation quantization, selected full vectors stop at ordinal 99, and unload/reload/rebind is untested. The [diagnostic report](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-direct-readout-lifecycle-full-logits-hybrid-seed42-3word-4m-2026-10-01.md) preserves the complete log, ROM hash, and per-vector errors.

The numerical checker used the carried-forward `1e-5` absolute full-logit gate. Sol Medium reviewed the threshold separately: it is a practical provisional bound with observed headroom, but was chosen after earlier scalar captures; it was frozen before this direct-readout diagnostic and should be revisited if the numerical contract changes. These checks close fixed-fixture correctness and bounded lifecycle gates for this candidate only. Arbitrary prompts, broader activation coverage, dense-GQA, and physical performance remain open.

## 2026-10-01 — real SmolLM2 layer-0 block agrees with direct host oracle

Ran the pinned SmolLM2-135M-Instruct groupwise-INT4 weights through one complete layer-0 block in Ares for position 36 of the 37-token chat-template prompt `In 1945 Japan`. The N64 computes embeddings, RMSNorm, prefix K/V, target Q, RoPE/GQA, O projection, residuals, and SwiGLU MLP. An independent host implementation uses the same packed affine weights and per-vector INT16 RNE encoding. Direct Ares-to-oracle stage comparisons end at maximum absolute error 0.000533 and RMSE 0.000121; no compared stage has any values over 0.01. Differences first become visible in gate/up projections after a roughly 1-micro post-norm difference. Quantized activation-boundary changes are a hypothesis that still needs checking.

The validation run took 122,485,720 Ares guest ticks (2.613 seconds) with an augmented 2,764,096-byte reference pack in an 8 MiB Expansion Pak map. An earlier run using the smaller MLX-only reference pack took 120,021,557 ticks (2.560 seconds). These are one-block emulator results, not full-token latency or physical N64 performance. The comparison also shares the exported tensor pack and does not independently validate every exporter/model convention. See the [direct host-oracle report](../benchmarks/n64/results/ares-v148-native-macos-arm64-smollm2-layer0-block-g64-oracle-8m-2026-10-01.md).

Next, compute all 37 layer-0 outputs on N64 with each position attending only to its own causal prefix. Compare all outputs against the host oracle and pass genuine N64 activations to layer 1. Investigate quantized gate/up inputs and scales, then validate a full layer-1 prefix before expanding through all 30 blocks, final norm, tied vocabulary head, and token generation.
