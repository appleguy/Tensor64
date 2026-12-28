# TinyBrainBot v6 decode and locality replay

Run the following from this folder on a host. Use the original publisher
[Q8_0 file](https://huggingface.co/nkthebass/tinybrainbot-360m-a75m-v6-think/tree/97075ade5107b384c1587ae6365dc40ecb754d72).
The probes consume one short label and whitespace-separated native prompt
IDs per line on stdin. Use at least two independent prompts. The decoder
is greedy and stops at ID 7, ID 1 or the remaining reply budget. Each
128-position window includes the complete formatted prompt, special tokens
and generated IDs. The quantization probe caps its step count separately
for each prompt. Other context lengths are for PC experiments only.

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math trace_v6.c vocab.c -lm -o tb-trace
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math quant_probe.c vocab.c -lm -o tb-quant
cc -std=c11 -O2 -fsanitize=address,undefined test_quant_probe.c vocab.c -lm -o tb-test
./tb-test
./tb-trace "$MODEL" < prompts.txt > direct.tsv
./tb-quant "$MODEL" 6 128 --stdin < prompts.txt > plain.tsv
./tb-quant "$MODEL" 6 128 --stdin --weighted < prompts.txt > weighted.tsv
./tb-quant "$MODEL" 6 128 --stdin --weighted --keep-down < prompts.txt > mixed.tsv
./tb-quant "$MODEL" 7 128 --stdin --weighted --keep-down < prompts.txt > seven.tsv
PYTHONPATH=../../.. python3 -m codesign.event_sim.tinybrain_v6 direct.tsv plain.tsv weighted.tsv mixed.tsv seven.tsv --deep
```

The host probe re-encodes only expert coefficients in a private mapping.
It keeps the existing block stride for arithmetic. BYTES projects dense
bit packing with one FP16 scale per 32 codes. The weighted variant fits
gate and up scales to input second moments on one disjoint tides prompt.
Unobserved experts use ordinary scales. Keep the calibration text apart
from all prompts under test. No packed GGUF is produced.

The replay checks the Q8 route and ID sequence between readers. It scores
next-token drift under forced Q8 history and exact output agreement on
independent generation. Inspect answer quality separately. It excludes
the first prediction from steady state, fits pins on the other prompts,
starts dynamic caches empty and reruns each free route at two context
lengths. The ideal future-aware miss count is an unattainable reference.
Deep mode searches one, two and four staging slots and fits per-layer
pin and LRU allocations by dynamic programming. Selection after replay
is exploratory. Durations include per-layer routing barriers.

Only the direct estimate describes the current reader. It uses the
observed BRAM command histogram, the linked VR4300 loop and an attention
estimate. It omits extra CPU, filesystem, display and cache costs.
Staged modes require a new layout and accelerated kernels. They borrow
projection and attention rates, assume hot fixed assets and contiguous
expert bundles, and omit pack conversion and bank contention. The stock
and tuned modes serialize SD and cart PI. The concurrent sensitivity uses
experimental Image C rates. None establishes measured console throughput.

## Resident Q8_0 head band

The opt-in [RSP fixture](../rsp_weight_format_bench/q8_block_test.c) uses
synthetic weights. Its [exporter](../rsp_weight_format_bench/export_q8_band.py)
transposes the 128 × 768 band once at build time. Both layouts use 104,448
bytes each. Only the comparison needs both layouts resident. The interleaved
arm transfers codes directly to DMEM and still pays for activation
quantization, cache work, SP transfers, RSP launch and wait, decoding scales,
accumulation and winner selection. IMEM loading and cartridge I/O are outside
the interval. A tied embedding lookup can read the 6,528-byte group and
extract one lane to recover an 816-byte row.

From the repository root, check a single captured log offline and request
the corresponding optional Tick scenario on an existing trace.

```sh
python3 -m benchmarks.n64.tinybrain.verify_q8_band ares-run.log
python3 -m unittest benchmarks.n64.tinybrain.test_q8_band codesign.event_sim.test_q8_head_band
python3 -m codesign.event_sim.tinybrain_v6 direct.tsv --q8-head-band 517 517 --q8-head-cpu-issue-floor
```

The checker expects raw Q8 lines, including the four Count splits in
control, interleaved, interleaved, control order. Keep the original capture
with its source clock. Ares counts describe emulator behavior. The 517
clocks per call assume one-cycle accumulator forwarding. The issue floors
apply to the linked nonzero fixture. Check `unpriced_cpu` before interpreting
the subtotal. This opt-in report leaves token replay rates unchanged.

### Check the scale distribution

Run `python3 -m benchmarks.n64.tinybrain.q8_scale_profile "$MODEL"` from
the repository root on the original v6 file. The reader uses the same
directory offsets as `tinybrain.c` and reports aggregate counts from the
32,000 × 768 tied head. It opens the GGUF read-only.

The synthetic timing fixture uses only powers of two. The
[VR4300 manual, p. 232](https://hack64.net/docs/VR43XX.pdf#page=232)
describes an early exit for such multiplies. Compare the scale histogram
before extending a fixture rate to other data. The scale alone cannot
predict early exits caused by activations or integer sums.

Positive normal binary16 values widen exactly by forming binary32 bits
`(h << 13) + 0x38000000` in unsigned 32-bit arithmetic. Use this shortcut
only for planes known at export to contain exclusively those values. Signed
values, zero and subnormal scales require the general conversion.

### Compare the reducers

The [reducer benchmark](../rsp_weight_format_bench/q8_reduce_bench.inc)
keeps the 48 RSP calls fixed. It multiplies activation and weight scales
in FP32, multiplies the integer sum by that scale, then adds in increasing
block order. The [generic GGML Q8 dot](https://github.com/ggml-org/llama.cpp/blob/79513e8fbb9d1d668b5d5f085789576aa077b061/ggml/src/ggml-cpu/quants.c#L459-L485)
uses the same ordering of the scale product and integer sum. This fixture
keeps the activation scale in FP32.

Use the same offline checker for a single `q8_reduce_test.z64` log.
It puts the one vector quantization and cache writeback in `vector_prep`
and the eight timed passes in `bands`. The forward and reverse passes use
the same dyadic scales. Untimed checks also cover general signed finite
scales and positive normals with nonzero mantissas.

Run `python3 -m codesign.event_sim.q8_head_reduce --help` for the separate
Tick comparison. Supply linked reducer instruction counts for the exact
build. Use `--bands 250` for a 32,000-row projection with one vector
preparation. The widened arm adds 6,144 bytes per band and 384 bytes to
a tied eight-row gather. Keep the embedding access outside the head total.

## Check the full output head

Run on the host from this directory. The only changed calculation is the
32,000-row projection of the final normalized activation. The original
GGUF, prior expert routes, KV cache arithmetic and tokenizer are shared.
Use the publisher prompt IDs in the same order as the native route trace.
For a JSON prompt file, use its `prompt_ids` field only. The reference
decisions come from the native port.

```sh
set -o pipefail
cc -std=c11 -O3 -fno-fast-math -ffp-contract=off q8_head_probe.c vocab.c -lm -o tb-head
prompts() { jq -er '.results[] | [.name, .prompt_ids[]] | @tsv' "$SHOWCASE"; }
prompts | ./tb-head "$MODEL" matched "$TRACE" | jq -se 'select(length>0)' > matched.json
prompts | ./tb-head "$MODEL" free | jq -se 'select(length>0)' > free.json
prompts | ./tb-head "$MODEL" free 2 0.05 | jq -se 'select(length>0)' > gap.json
python3 q8_head_quality.py matched.json free.json gap.json --gap 0.05
```

The matched run checks each native winner and all ordered expert IDs,
including prompt prefill, against the `trace_v6.c` TSV. It scores both
heads on the same vector and recomputes the original four-accumulator dot
for the quantized top two and top four. Ties favor the smaller token ID.
Each free run feeds back its own winner. A gap at or below the threshold
rescans the two selected rows with the original FP32 activation.
The comparison checks the common prefix, then reports the first different
token and whether the bytes after the last closing think tag changed.
Later decisions in divergent histories are separate observations.

From the repository root pass the matched JSON array to
`python3 -m codesign.event_sim.q8_head_rescore MATCHED --placement cart`.
The optional cost model charges grouped reads of the pre-interleaved head.
The host check reads native rows directly and supplies no N64 timing.

### Fresh prompt comparison

The 16 prompts in [head_heldout.tsv](head_heldout.tsv) use the native
single-turn template. Keep the original inclusive `0.05f` cutoff on this
set. From this directory, with the original GGUF and the existing
`llama-tokenize` (llama.cpp revision `79513e8`) on the host, run in Bash

```bash
set -eo pipefail
while IFS=$'\t' read -r label question; do
    printf ' <|user|>\n%s\n<|end|>\n<|assistant|>\n' "$question" |
        llama-tokenize -m "$MODEL" --stdin --ids --no-bos --no-escape \
            -t 1 -tb 1 --device none -ngl 0 |
        jq -er --arg label "$label" '[$label, .[]] | @tsv'
done < head_heldout.tsv > heldout.ids
./tb-trace "$MODEL" < heldout.ids > heldout.tsv
./tb-head "$MODEL" matched heldout.tsv < heldout.ids | jq -se 'select(length>0)' > native.json
./tb-head "$MODEL" free < heldout.ids | jq -se 'select(length>0)' > raw.json
./tb-head "$MODEL" free 2 0.05 < heldout.ids | jq -se 'select(length>0)' > rescued.json
python3 q8_head_quality.py native.json raw.json rescued.json --gap 0.05
```

Check the first divergent token, answer bytes and EOS position and ID
separately. A matching continuation inherits any errors in the native answer.
Use `--linked-selection` in the Tick comparison for the standalone
[selection fixture](../q8_head_select_bench/q8_head_select.c). Its two input
orders give branch sensitivities. The four final token IDs per step cannot
reconstruct local promotion counts.

Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-v35.4

Band and head integration · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-v35.5 through trial-v35.7 and trial-v35.9

128-position update · Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.20.1
