# V6 cache precision at 128 total tokens

Keep the publisher’s Q8_0 model and the native FP16 cache as the control.
The [current decision and results](https://studio.scottgoodson.com:15003/t64/reports/current.html#kv-quality)
separate the memory saved by compiling for 128 positions from any additional
saving from lower precision.

## Replay on PC

Run the following from the repository root. The driver uses the installed
Flux CPU harness, the existing read-only GGUF and the saved tokenizer inputs
from the expert and output-head studies. Substitute a new output path for a
new experiment.

```sh
python3 -B benchmarks/n64/tinybrain/kv_quality.py --self-test --ref f9b61b4c7
python3 -B benchmarks/n64/tinybrain/kv_quality.py --ref f9b61b4c7 --workers 10 > all.jsonl
python3 -B benchmarks/n64/tinybrain/kv_quality.py --summary all.jsonl
```

The seven original prompts must reproduce the archived native token IDs
through the cap. Sixteen further prompts come from the head probe. Every arm
sees the same formatted input. Each runs on two histories.

1. Feed the reference continuation one token at a time. Count changes in the
   most likely token and average the full 32,000-way KL divergence in nats
   from the reference to the candidate. This weights long replies more.
2. Let the candidate generate greedily from the first disagreement until
   stop or the total limit. Compare token IDs, stopping and the exact text
   following the last closing reasoning tag. Only count exact stopped text
   when both answers stop. Review the changed replies for meaning separately.

The first PC pass used all 128 inputs and could predict one extra output.
The strict run replaced every affected prompt across every variant. To check
that merge, use `--summary panel.jsonl --replacement boundary.jsonl`.
The driver checks that all retained forced and free prefixes match and that
every merged sequence fits. A new run uses the strict limit directly.

## Arithmetic

Each layer stores rotated keys and unrotated values. For each head and
position, divide a group’s largest absolute value by 127 and round the
values to signed bytes. Key and value scales are independent. Quantize
with a float scale, then round the saved scale if the format specifies half.
The native path uses FP16 storage and float attention. Keep the reference
softmax and all weights fixed.

| Arm | Storage | Extra arithmetic change |
|---|---|---|
| byte | 64 values per FP32 scale | Reconstruct for float attention |
| key_only, value_only | Same on one side, other side FP16 | Float attention |
| half32, half64, group16 | 32, 64 or 16 values per FP16 scale | Float attention |
| narrow | Same as byte | Query ±127, value coefficients 0–255 |
| wide | Same as byte | Query ±8191, value coefficients 0–32767 |
| full16 | Same as byte | Query ±32767, value coefficients 0–32767 |

For the integer cases, recover the logit with the per-head query scale,
the cached key scale and 1/8. Fold each value scale into its softmax
coefficient before quantizing. The host uses exact signed 32-bit dot sums.
This models operands for [the RSP path](../kernels/rsp_attention_kv.S).
Console implementation still needs V6’s three query heads per KV head
and its own timings. Host scratch allocations do not predict RDRAM use.

[KIVI](https://arxiv.org/abs/2402.02750) distinguishes key and value axes.
[KVQuant](https://arxiv.org/abs/2401.18079) also studies quantizing keys
before rotary embedding. This narrower test uses post-rotation, per-position
storage compatible with the existing kernel. It cannot rank those other designs.

tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.19
