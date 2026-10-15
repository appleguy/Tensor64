# Tensor64 published-SLM simulations: checkpoint-exact geometry and missing kernels (2026-10-15)

**Lane C: Co-design & Validation.** Source commit at start 5d89c1d. Work deliberately excludes concurrent production N64, WRX80 CUDA training, tape and other agents. Run check_upstream_main_only.sh before further edits.

## What is now real, versus merely analytical

1. Falcon-H1-Tiny-90M-Instruct: pinned e6389502, existing 52,104,960-byte T64FHM01 pack. All 217 packed matrices parsed from the actual binary directory, with 24x9 projections and one tied vocabulary matrix. Default 7 pinned head slabs scenario. No full physical Falcon decode timing known.
2. SmolLM2-135M-Instruct: pinned 12fd25f, original local 134,515,008-parameter BF16 checkpoint plus older 76,322,624-byte T64SMF01 model pack. All 211 packed tensor shapes matched original safetensors. Current decoder accepts only T64SMF03, so **not directly runnable**; its pack also exceeds 64MiB flat ROM mapping.
3. IBM Granite 4.0-H-350M: original public BF16 680,704,864-byte safetensors stored in private Mac checkpoint workspace; exact full-file SHA256 **5e8e1b9957216467f080a186b13ef8886f23a6da273f55b8287f41de54faafc7**, independently matched Hugging Face LFS SHA256 for pinned commit **3b17b717b8f2f5d305b0a92c1491e239aeda19c8**. Binary header SHA/370 tensor entries independently verified, summing **340,332,224 real parameters**. Model config: 28 Mamba-2 and 4 attention layers, **no MoE experts** despite class name.
4. LiquidAI LFM2.5-230M: original public BF16 459,401,112-byte safetensors saved privately; full SHA256 **f630da86651136c9aee893b04b7542007e90fdd718355358e57e7ecc31517cfd**, matched Hugging Face LFS SHA256 for pinned revision **40cb2ad3b3044d5a41eee083a6103c8b523afa45**. Actual header has **132 tensor entries, 229,693,184 real parameters**; config has 8 finite convolution + 6 grouped-query attention layers.
5. Mamba-130M: safetensors binary header accessed by pinned byte ranges, SHA/242 tensor entries, **129,135,360 parameters**. Entire FP32 checkpoint not downloaded. Pure 24-layer Mamba control. Unlike matrix GEMVs, its 2D per-channel A_log transition-state table is not streamed every token by default; the layer-graph builder explicitly excludes A_log from the GEMV tally.

None of the model parameters above were synthesized. The two newly acquired full weight files and older Falcon/SmolLM2 data remain **outside the public Git checkout**, at the private Tensor64 working assets under t64q1/checkpoints/real_open_slms_20261015. Do not publish weights, prompts, personal data or private telemetry. These acquisitions are for private research; licenses and release rights remain separately governed.

## Exact checkpoint geometry and comparison

- Parsed real packed matrices: Falcon 217; SmolLM2 211. Source: codesign/tools/real_checkpoint_execution_plan_v1.py, outputs under codesign/candidates/real-checkpoint-plans-v1.
- Actual published safetensors binary metadata + per-layer operator graph: IBM 370, Liquid 132, Mamba 242 tensors; source: codesign/tools/hf_real_checkpoint_shape_rooflines_v1.py. It makes exact HTTP Range reads of the **revision-pinned binary** and validates every tensor offset and total parameter count, then supports deterministic offline replay.
- Hypothetical affine INT4 G64: **32 code + 2 BF16 scale + 2 BF16 bias bytes per 64 weights**, with any per-row padding accounted. Previous checkpoint-sweep v1 mistakenly used scale-only 34 B/64; it is corrected here and the 23-checkpoint catalog regenerated. These are *not* quantized/checkpoint-converted values, verified Tensor64 code paths, or native inference timings.
- For each candidate, per-layer dense matrix geometry is derived from actual checkpoint tensors. The resulting sequential operator descriptors label Mamba scan, finite causal convolution or GQA as **UNMAPPED**, not artificially calibrated to Falcon or the synthetic e2e decoder.
- Physically measured 14.763 **decimal MB/s** optimized PI rate gives a conditional transfer-only lower bound for the assumed full-matrix-stream schedule. It excludes Mamba scan/conv CPU, attention, RSP, synchronization, memory interference, and extended-cartridge bank switching. It does not supply a reusable 2.9% validation error or an executable performance simulation.

## Physical N64 architecture blockers

- IBM BF16 recurrent state: 28 Mamba layers x 48 heads x 32 channel/head x 128 state x 2 bytes = **11,010,048 bytes** just for SSM state, greater than 8MiB RDRAM. Four layers of 256-token hot BF16 GQA KV add 1,048,576 bytes, and convolution state adds ~301KB. Compression / offloading is mandatory before a physically runnable model; any INT8/INT4 state requires precision/quality testing.
- Liquid BF16 GQA hot KV at 256 positions: **3,145,728 bytes**, plus 49,152 bytes of convolution history. This is a much better state-memory fit, but full streamed weights still require an unfavorable large PI budget.
- Full dense checkpoint replay, even with INT4 affine hypothetical packing, misses Tensor64's 1–1.5 tokens/s target on PI transfer alone. This is an argument for small resident/recurrent cores, shared-weight looping, sparse conditional computation, learned shortlisting or aggressive numeric compression, **not** a claim that any of those changes preserve published-checkpoint quality.
- Ares Falcon timings are emulator observations, not console measurements. The per-stage synthetic decoder held-out +2.9% result is a different model family and cannot be applied to these checkpoints.

## Concrete next bounded steps

1. Inspect exact current physical capture queue and SC64 lock before any console work. Do not reset a busy console.
2. Convert the original SmolLM2 MLX INT4 model to T64SMF03, hash and validate source tensor ordering, then run native host golden-output comparison. Do not edit the old pack. Avoid installing large dependencies globally; use an isolated environment if needed.
3. Quantize one checkpoint-derived IBM Mamba-2 layer and one Liquid finite-convolution+GQA layer (real BF16 values) into candidate RSP-compatible layouts. Test correctness/precision, and quantify state representation needs using independent tokens.
4. Ingest their real tensor execution graphs through existing Tensor64 semantic-operation/Timeloop/Chakra interfaces. Use explicit unsupported-op failures and kernel-specific calibration ranges.
5. Freeze per-stage and end-to-end predictions **before** an exclusive physical N64 test, then score separately for PI, RSP, CPU, memory high water, and full token latency. Never extrapolate the synthetic-decoder 2.9% error bar.
6. Run the full catalog again to identify whether other small models, especially sparse/looped ones, can overcome the PI floor without sacrificing quality; report full checkpoint fidelity vs transformed model separately.

## Commands

```bash
python3 codesign/tools/sweep_real_checkpoints.py --offline
python3 codesign/tools/real_checkpoint_execution_plan_v1.py
python3 codesign/tools/hf_real_checkpoint_shape_rooflines_v1.py
python3 -m unittest codesign.tests.test_real_checkpoint_sweep codesign.tests.test_real_checkpoint_execution_plans_v1 -v
```
