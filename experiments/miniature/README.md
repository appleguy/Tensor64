# Matched miniature architecture experiment

This experiment trains two small causal language models with the same tokenizer, data split, parameter scale, optimizer, token schedule, and evaluation code. It supplies the missing architecture evidence for the Phase 0 gate. It is not an N64 runtime and does not select the production architecture.

## Candidate pair

| Setting | Dense control | Hybrid candidate |
|---|---:|---:|
| Hidden width / layers | 128 / 6 | 128 / 6 |
| Query heads / KV heads | 4 / 2 | 4 / 2 in the two attention layers |
| Attention head width | 32 | 32 |
| SwiGLU width | 256 | 256 |
| Mixer schedule | 6 GQA | conv, conv, GQA, conv, GQA, conv |
| Vocabulary | 8,192 tied byte-BPE | same tokenizer |
| Training context | 128 | 128 |
| Convolution | none | gated causal depthwise, kernel 3 |

Both models use pre-norm residual blocks, RoPE for attention, tied input/output embeddings, and the same SwiGLU FFN in every layer. The hybrid mixer follows the structure in the public LFM2 implementation: a three-way input projection, elementwise gate before a depthwise causal convolution, a second gate after the convolution, then an output projection. The miniature omits LFM2-specific attention normalization and other source details, so it is an LFM2-inspired family probe rather than a checkpoint reproduction.

The architectural parameter formulas give 1,934,976 trainable parameters for dense GQA and 2,002,048 for the hybrid, a 3.5% difference including the tied 8K embedding/output table and norm vectors. Excluding the embedding table and final norm, the hybrid has about 7.6% more parameters. Its mixer submodules have about 22.7% more parameters, so this is a controlled mixer-family comparison at nearly equal total size, not equal mixer parameters or compute. The scripts record the actual MLX parameter count for each run.

At context 128, the FP16 state estimate is 192 KiB of KV for dense GQA. The hybrid uses 64 KiB of KV plus 2 KiB of convolution history, 66 KiB total. These are shape-derived state sizes, not measured N64 throughput. Fixed per-row weight-only evaluation measured INT8 retention near zero loss change and about +0.04 nats/token for INT4 on both variants. Estimated INT4 payloads, including row scales and per-row padding, are 1,030,656 B dense and 1,068,544 B hybrid; the corresponding INT8 hybrid payload is 2,068,480 B. The Ares complete-block capture found its tested packed INT4 kernel slower than widened INT8. Matched model-derived FFN traces and explicit quantization edge fixtures have completed for all six checkpoints at both 4 MiB and 8 MiB. The frozen hybrid seed-42 INT8 pack now runs 100-token scalar-CPU decodes for fixed, pretokenized 3-, 8-, and 16-word prompts under Ares; every output sequence matches its host reference. The 3-word case also runs at 8 MiB. See the decoder captures in `benchmarks/n64/results/`; arbitrary prompt handling and physical calibration remain open.

## N64 hybrid INT8 pack and resident-memory gate

`export_n64_model.py` exports the frozen short-convolution + periodic-GQA seed-42 checkpoint as a deterministic, self-describing v2 pack. Rank-2 tensors use symmetric per-output-row INT8 codes and FP32 scales; rank-1 norm vectors stay FP32. The pack contains 52 tensors and is 2,073,808 B including its header, records, and alignment padding. The raw artifact and a manifest with source/output hashes are preserved in `benchmarks/n64/results/`.

The N64 ROM reads the complete pack directly into one aligned allocation, validates tensor names/shapes and all ranges/scales, then points tensor views into that buffer. It reserves 131,072 B of FP32 KV state, 4,096 B of FP32 convolution history, and 45,952 B of prompt, activation, logits, and RSP scratch. Pack + descriptors + state/workspaces use 2,257,008 requested bytes. Fixed-prompt decodes run under Ares for 3-, 8-, and 16-word inputs at 4 MiB, and the 3-word input also runs at 8 MiB. The system heap retains about 747 KiB free on the 4 MiB runs and 4,941,520 B on 8 MiB. Selected full-logit captures compare all 8,192 values at outputs 1, 50, and 100, with a maximum observed absolute error of 3.82e-6 and exact output-ID agreement; their [reports are indexed here](../../benchmarks/n64/README.md#selected-full-logit-comparisons). A separate diagnostic ROM passes same-runtime A→B→A replay and context-boundary checks; its extra static storage means its memory profile should not be compared with the ordinary decoder. The heap snapshots do not include linked image sections or stack, and full-vector logging affects diagnostic captures. Arbitrary prompt handling and physical-console calibration remain open.

## Data and tokenizer

The first controlled corpus is Salesforce WikiText-103 raw (`wikitext-103-raw-v1`) pinned to dataset revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Its dataset card lists CC BY-SA 3.0 and GFDL. The 8,192-token byte-level BPE is trained on the training split only; validation and test remain held out. The preparation script appends one LF to each Parquet text row, applies no Unicode normalization, checks exact decode round-trips and UTF-8 byte accounting, and records source, tokenizer, and encoded-array SHA-256 values.

This corpus is a reproducible English text-modeling pilot, not a representative final Tensor64 corpus and not evidence of broad instruction-following, reasoning, or general helpfulness. A vocabulary comparison (4K/8K/16K) is a separate experiment so it does not confound the first architecture pair.

## Matched training protocol

- Native macOS/arm64 and Apple MLX GPU; current observed environment: Python 3.14.7, MLX 0.32.1, NumPy 2.5.3. No x86 container.
- Batch size 16, context 128, AdamW, peak learning rate `1e-3`, weight decay `0.1`, 100-step warmup, cosine decay. Exact training tokens are `steps × 16 × 128`.
- A saved PCG64 schedule keyed by the training token-array hash gives both models the same sequence starts for each seed. The loader verifies tokenizer, token-array, and byte-array hashes before training. Seed, schedule hash, versions, configuration, source hashes, and checkpoint hash are saved beside each run.
- The first smoke/pilot run is 1,998,848 tokens (`976` steps) per model and seed 42. The 10,000,384-token (`4,883`-step), three-seed comparison is a fresh paired experiment, not a continuation of the pilot: the learning-rate schedule and optimizer state differ. Record every paired-seed result; do not interpret a one-seed lead as an architecture decision.
- Validation scores every next-token target once in non-overlapping blocks of up to 128 targets; each block starts from its preceding token and uses a causal context up to 128. It reports loss, perplexity, and bits per UTF-8 byte. Keep test data closed during training; after all full runs and the validation-based comparison are frozen, `evaluate.py` loads the six saved checkpoints and evaluates test once. The byte denominator comes from ByteLevel token strings and is checked against reconstructed UTF-8 rows.
- Starting with FP32 training checkpoints, quantize every rank-2 tensor (including the tied embedding table and depthwise kernels) per output row; leave 1D RMSNorm vectors in FP32 and store FP32 row scales. INT8 uses symmetric `[-127,127]`; INT4 uses `[-7,7]`; both use max-absolute row scaling and ties-to-even. Evaluation dequantizes weights back to FP32, so this measures weight-only quality retention and estimated storage, not activation quantization or N64 execution fidelity.

## Setup and run

Use the native project Python, which already has MLX installed, in a small isolated environment for Tokenizers and PyArrow:

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r experiments/miniature/requirements.txt
.venv/bin/python experiments/miniature/prepare_data.py --vocab-size 8192
```

By default, raw data and token arrays live under `~/Library/Caches/Tensor64/miniature/data` and do not enter Git. Train the paired pilot with:

```sh
mkdir -p eval_outputs/miniature
.venv/bin/python experiments/miniature/train.py \
  --data-dir ~/Library/Caches/Tensor64/miniature/data \
  --output-dir eval_outputs/miniature \
  --variant dense_gqa --seed 42 --steps 976

.venv/bin/python experiments/miniature/train.py \
  --data-dir ~/Library/Caches/Tensor64/miniature/data \
  --output-dir eval_outputs/miniature \
  --variant shortconv_periodic_gqa --seed 42 --steps 976
```

Training now writes three fixed-prompt continuations to each run's
`samples.jsonl` at initialization, every 1,000 steps, and the final step. The
prompts contain 3, 8, and 16 words, and each sample generates 100 tokens. The
sample interval, length, temperature, top-k, and sampling seed are recorded in
`config.json`; set `--sample-every 0` to disable capture. These samples are
qualitative checks on a base language model, not instruction-following tests.
They use top-k sampling with temperature 0.8 and recompute the most recent 128
tokens for every step, so this path is for observation and is not an N64
runtime performance measurement.

Generate comparable samples from existing frozen full checkpoints with:

```sh
.venv/bin/python experiments/miniature/generate_samples.py \
  --data-dir ~/Library/Caches/Tensor64/miniature/data \
  --run-root eval_outputs/miniature/full \
  --variants dense_gqa shortconv_periodic_gqa --seeds 42 \
  --output eval_outputs/miniature/full/generated-samples.jsonl
```

The fixed prompts are `In 1945 Japan`, an eight-word historical opening, and a
16-word explanation opening. Sample output is stored separately from loss and
perplexity. The standalone sampler records checkpoint and tokenizer hashes;
training samples record run identity and step. Both record decoding settings
and sampling seeds.

Training logs, data, schedules, checkpoints, and evaluation outputs are ignored by Git. The tracked sources are the protocol, model, data preparation, training, sample-generation, and evaluation scripts. Do not write `docs/MODEL_ARCHITECTURE_DECISION.md` as a final choice until the matched evidence and hardware calibration support it.

After the three paired full runs (seeds 42, 43, 44; 4,883 steps each), evaluate all six final checkpoints on test with:

```sh
.venv/bin/python experiments/miniature/evaluate.py \
  --data-dir ~/Library/Caches/Tensor64/miniature/data \
  --run-root eval_outputs/miniature/full
```

Measure validation retention first, then run the same frozen quantizer on test:

```sh
.venv/bin/python experiments/miniature/quantize_evaluate.py \
  --data-dir ~/Library/Caches/Tensor64/miniature/data \
  --run-root eval_outputs/miniature/full --split validation

.venv/bin/python experiments/miniature/quantize_evaluate.py \
  --data-dir ~/Library/Caches/Tensor64/miniature/data \
  --run-root eval_outputs/miniature/full --split test
```

## References

- [WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
- [Hugging Face Tokenizers quicktour](https://huggingface.co/docs/tokenizers/main/en/quicktour)
- [Official MLX Transformer LM training example](https://github.com/ml-explore/mlx-examples/tree/main/transformer_lm)
- [Hugging Face Transformers LFM2 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py)

## Status

The seed-42 pilot, three paired full runs, held-out test evaluation, fixed INT8/INT4 weight-only validation/test runs, and seed-42 generation examples are complete. See [`docs/PHASE0_MINIATURE_RESULTS.md`](../../docs/PHASE0_MINIATURE_RESULTS.md) for quantitative provenance, and [`docs/PHASE0_GENERATED_SAMPLES.md`](../../docs/PHASE0_GENERATED_SAMPLES.md) for the qualitative samples and first end-to-end milestone. The hybrid remains the provisional integration path and dense remains the control. Both now run through the direct-readout Ares decoder route, but dense selected intermediate full logits exceed the provisional host-parity tolerance; no final architecture has been selected. The matched runtime evidence and next diagnostic are in [`benchmarks/n64/README.md`](../../benchmarks/n64/README.md#matched-dense-gqa-control).
