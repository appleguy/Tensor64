# Tensor64 decoder lifecycle and context-boundary capture

**Date:** 2026-10-01

**Environment:** Ares v148 under native macOS/arm64, 4,194,304 bytes RDRAM

**Scope:** One resident runtime loads the hybrid INT8 pack once, then resets and decodes prompt A, prompt B, and prompt A again. Each accepted request exactly fills its 128-token prompt-plus-output budget.

## Result

| Trial | Prompt tokens | Output tokens | Host IDs exact | Max full-logit absolute error | Mean error |
|---|---:|---:|---|---:|---:|
| A1 — In 1945 Japan | 4 | 124 | yes | 3.8149414e-06 | 5.5608396e-07 |
| B — During the early years of the twentieth century, | 13 | 115 | yes | 9.845459e-07 | 5.4029153e-08 |
| A2 — In 1945 Japan | 4 | 124 | yes | 3.8149414e-06 | 5.5608396e-07 |

Each trial compares 24,576 vocabulary values across full vectors at output ordinals 0, 49, and 99. All selected top-two IDs and all generated IDs match their fresh host references. A1 and A2 also match each other exactly across all generated IDs and each selected FP32 vector after an intervening different prompt. The ROM's direct replay check and independent log parser both report exact equality.

The absolute full-logit limit is `1e-05`. It was chosen after observing these captures, so it is **post-hoc here**; predeclare it before the next expanded numerical suite. Per-vector maxima and worst token IDs are: A1 ordinal 0: 3.8149414e-06 at token 3593; A1 ordinal 49: 1.9119092e-06 at token 1518; A1 ordinal 99: 1.9541992e-06 at token 1630; B ordinal 0: 9.845459e-07 at token 393; B ordinal 49: 4.7619629e-08 at token 1304; B ordinal 99: 4.6826171e-08 at token 1304; A2 ordinal 0: 3.8149414e-06 at token 3593; A2 ordinal 49: 1.9119092e-06 at token 1518; A2 ordinal 99: 1.9541992e-06 at token 1630.

Each accepted request uses the full prompt-plus-output count of 128. The final generated token is placed at sequence position 127, but the decoder does not run a forward step there because that token has no successor to predict. A separate isolated probe accepted a finite-result `decoder_step` at position 127 and rejected position 128; it does not establish host parity for a contiguous 128th forward step. An over-limit request was rejected before changing KV state, convolution state, prompt IDs, or logits, and the direct position-128 rejection left those buffers byte-identical. Exact context-check fields: `T64BENCH,MODEL_CONTEXT_CHECK,last_position=127,last_position_accepted=1,last_position_finite=1,over_limit_rejected=1,request_buffers_unchanged=1,position_128_rejected=1,step_buffers_unchanged=1`.

The captures use deterministic greedy decoding, not a quality evaluation. The diagnostic lifecycle ROM has additional static replay storage; its memory footprint is not the ordinary runtime profile. Ares counters do not calibrate physical N64 performance.

## Artifact identity

- ROM SHA-256: `dbc65f98c10dad37d4fe08d2355cfae88c30ecd1b7d17c01b5bd637b706ab7de`
- Ares log SHA-256: `d1ec66c30f76c484d5a13c829d238aaaba040fa9f2bb1168c861c63c4f23d8d5`
- Prompt A host reference SHA-256: `a41db434af768331cbd3160fc3c6b07458504f7383682bcf5bf553ef74860b95`
- Prompt B host reference SHA-256: `df8c12e47db7d3c0585baf9c7aeb5dee618e58d16ecd6c572b0167e642352721`
- Ares warnings: 0

## Reproduction

From the repository root:

```sh
set -e
(
  cd benchmarks/n64
  N64_INST=/Users/tech/.local/share/n64-toolchain make -B \
    MODEL_WEIGHTS_FILE=results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin \
    MODEL_PROMPT_FIXTURE=3 MODEL_LIFECYCLE=1 MODEL_FULL_LOGITS=0
  cp tensor64_bench.z64 /tmp/tensor64-model-lifecycle-reproduction.z64
)
T64_TOKENIZER_PATH="$HOME/Library/Caches/Tensor64/miniature/data/wikitext103-byte-bpe-8192.json"
T64_PACK_PATH=benchmarks/n64/results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin
.venv/bin/python experiments/miniature/n64_decode_reference.py \
  --pack "$T64_PACK_PATH" --tokenizer "$T64_TOKENIZER_PATH" \
  --prompt "In 1945 Japan" --max-new-tokens 124 \
  --full-logit-ordinals 0 49 99 --output /tmp/tensor64-lifecycle-a.json
.venv/bin/python experiments/miniature/n64_decode_reference.py \
  --pack "$T64_PACK_PATH" --tokenizer "$T64_TOKENIZER_PATH" \
  --prompt "During the early years of the twentieth century," --max-new-tokens 115 \
  --full-logit-ordinals 0 49 99 --output /tmp/tensor64-lifecycle-b.json
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block --setting Nintendo64/ExpansionPak=false \
  /tmp/tensor64-model-lifecycle-reproduction.z64 \
  > /tmp/tensor64-model-lifecycle-reproduction.log 2>&1
.venv/bin/python benchmarks/n64/summarize_model_lifecycle.py \
  --log /tmp/tensor64-model-lifecycle-reproduction.log \
  --reference-a /tmp/tensor64-lifecycle-a.json \
  --reference-b /tmp/tensor64-lifecycle-b.json \
  --rom /tmp/tensor64-model-lifecycle-reproduction.z64 \
  --report /tmp/tensor64-model-lifecycle-reproduction.md
```
