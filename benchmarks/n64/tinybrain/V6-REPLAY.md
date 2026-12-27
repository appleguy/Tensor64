# TinyBrainBot v6 decode and locality replay

Run the following from this folder on a host. Use the original publisher
[Q8_0 file](https://huggingface.co/nkthebass/tinybrainbot-360m-a75m-v6-think/tree/97075ade5107b384c1587ae6365dc40ecb754d72).
The probes consume one short label and whitespace-separated native prompt
IDs per line on stdin. Use at least two independent prompts. The decoder
is greedy and will stop at token 7, token 1, the context limit or 256 new
tokens. The quantization probe requires room for the full requested budget.

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math trace_v6.c vocab.c -lm -o tb-trace
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math quant_probe.c vocab.c -lm -o tb-quant
cc -std=c11 -O2 -fsanitize=address,undefined test_quant_probe.c vocab.c -lm -o tb-test
./tb-test
./tb-trace "$MODEL" < prompts.txt > direct.tsv
./tb-quant "$MODEL" 6 256 --stdin < prompts.txt > plain.tsv
./tb-quant "$MODEL" 6 256 --stdin --weighted < prompts.txt > weighted.tsv
./tb-quant "$MODEL" 6 256 --stdin --weighted --keep-down < prompts.txt > mixed.tsv
./tb-quant "$MODEL" 7 256 --stdin --weighted --keep-down < prompts.txt > seven.tsv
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

Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-v35.4
