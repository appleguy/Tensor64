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

The architectural parameter formulas give 1,934,976 trainable parameters for dense GQA and 2,002,048 for the hybrid, a 3.5% difference including the tied 8K embedding/output table and norm vectors. The difference comes from the short-convolution input/output projections and kernel weights. The scripts record the actual MLX parameter count for each run.

At context 128, the FP16 state estimate is 192 KiB of KV for dense GQA. The hybrid uses 64 KiB of KV plus 2 KiB of convolution history, 66 KiB total. These are shape-derived state sizes, not measured N64 allocation or throughput. The models' ideal four-bit weight payloads are about 0.97 MB and 1.00 MB before scales, padding, activations, code, and runtime memory. The current Ares complete-block capture found its tested packed INT4 kernel slower than widened INT8, so quantized quality and N64 execution cost will be measured separately.

## Data and tokenizer

The first controlled corpus is Salesforce WikiText-103 raw (`wikitext-103-raw-v1`). Its dataset card describes more than 100 million tokens of verified Wikipedia articles and lists CC BY-SA 3.0 and GFDL. The 8,192-token byte-level BPE is trained on the training split only; validation and test remain held out. The pre-tokenizer has no Unicode normalizer and isolates CRLF/LF boundaries before ByteLevel encoding. The preparation script checks exact decode round-trips and records raw, tokenizer, and manifest SHA-256 values.

This corpus is a reproducible English text-modeling pilot, not a representative final Tensor64 corpus and not evidence of broad instruction-following, reasoning, or general helpfulness. A vocabulary comparison (4K/8K/16K) is a separate experiment so it does not confound the first architecture pair.

## Matched training protocol

- Native macOS/arm64 and Apple MLX GPU; current observed environment: Python 3.14.7, MLX 0.32.1, NumPy 2.5.3. No x86 container.
- Batch size 16, context 128, AdamW, peak learning rate `1e-3`, weight decay `0.1`, 100-step warmup, cosine decay. Exact training tokens are `steps × 16 × 128`.
- A saved PCG64 schedule gives both models the same sequence starts for each seed. Seed, schedule hash, data/tokenizer hashes, versions, configuration, and checkpoint hash are saved beside each run.
- The first smoke/pilot run is 1,998,848 tokens (`976` steps) per model and seed 42. If the training curve and validation pass are sound, extend to 10,000,384 tokens (`4,883` steps) and three paired seeds. Record every paired-seed result; do not interpret a one-seed lead as an architecture decision.
- Validation computes next-token loss on every held-out token with a sliding 128-token causal context and reports loss, perplexity, and bits per UTF-8 byte. Test is evaluated only after training. The byte denominator comes from tokenizer offsets checked against raw UTF-8 byte counts.
- Starting with FP32 training checkpoints, compare per-row INT8 and INT4 quantization retention using the same validation/test targets and the N64 rounding contract. This is a numerical-quality study; its host timings do not predict N64 performance.

## Setup and run

Use the native project Python, which already has MLX installed, in a small isolated environment for Tokenizers:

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

Training logs, data, schedules, checkpoints, and evaluation outputs are ignored by Git. The tracked sources are the protocol, model, data preparation, and training scripts. Do not write `docs/MODEL_ARCHITECTURE_DECISION.md` as a final choice until the matched evidence and hardware calibration support it.

## References

- [WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
- [Hugging Face Tokenizers quicktour](https://huggingface.co/docs/tokenizers/main/en/quicktour)
- [Official MLX Transformer LM training example](https://github.com/ml-explore/mlx-examples/tree/main/transformer_lm)
- [Hugging Face Transformers LFM2 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py)

## Status

Protocol and first training/data scripts are in progress. No miniature weights or architecture comparison results have been recorded yet. The architecture shortlist remains open.
