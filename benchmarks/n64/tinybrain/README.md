# TinyBrainBot v6 Think on Nintendo 64

This standalone libdragon ROM runs a 12-layer Mixtral decoder on the VR4300.
It streams the publisher's [360M-A75M v6 Think Q8_0 GGUF](https://huggingface.co/nkthebass/tinybrainbot-360m-a75m-v6-think/resolve/97075ade5107b384c1587ae6365dc40ecb754d72/tinybrainbot-360m-a75m-v6-think-Q8_0.gguf)
directly from a flash cartridge's SD card. See the [model card and chat template](https://huggingface.co/nkthebass/tinybrainbot-360m-a75m-v6-think/tree/97075ade5107b384c1587ae6365dc40ecb754d72).
The ROM contains two pretokenized questions and no weights or recorded replies.

## Build and run

Use a libdragon installation with FatFs and libcart. Build in this directory
with `N64_INST` set to the toolchain prefix.

```sh
make -j4
```

The result is `tinybrain.z64`. It requires 8 MiB of RDRAM, a cartridge
with libcart SD access and a contiguous FAT or exFAT model file at
`/T64/TB360.GGUF`. The file must be the original **408,867,040 bytes**.
The ROM checks the name in metadata, the layout of all 122 tensors and the
vocabulary index. The filename on the card can be changed at build time
with `make -B MODEL_PATH=/T64/TB360.GGUF`. The model reader opens it read-only.

Press **A** for the sky question or **B** for the bathroom mirror question.
The first menu defaults to A after five seconds. After an answer, A or B
starts a fresh sequence. The display streams all generated pieces, including
the model's thinking tags. The ROM uses **128 total positions**. The sky
prompt takes 14, leaving 114 for the greedy reply. The mirror prompt takes
27, leaving 101. Input counts include the template and special tokens.
The reply includes stop ID 7 or 1 if emitted, even when the decoder never
reads that ID back. Other context sizes are PC experiments only.

The debug log records `TB_PROMPT`, `TB_TOKEN`, `TB_DONE` and `TB_ERROR`.
Each token line has a zero-based index, generated ID and elapsed CPU
counter ticks. Index zero includes the whole prompt. The stop ID is logged
and excluded from the visible-piece count. Token timing excludes text
rendering and piece lookup.
`TB_BUDGET` reports input length and reply capacity. `TB_HEAP` samples
the heap base and current break at boot, after initialization, after
the first prediction and at the end. The break includes allocator slack.

## Precision and I/O

* The original tied 32,000 × 768 table, Q/K/V/output projections and all
  24 experts per layer stay in GGML Q8_0. Each group has 32 signed codes
  and one binary16 scale. See the upstream [block layout](https://github.com/ggml-org/llama.cpp/blob/79513e8fbb9d1d668b5d5f085789576aa077b061/ggml/src/ggml-common.h)
  and [Mixtral model](https://github.com/ggml-org/llama.cpp/blob/79513e8fbb9d1d668b5d5f085789576aa077b061/src/models/llama.cpp).
* Native FP32 router and normalization weights, FP32 activations, dot
  accumulators, softmax and residuals. All four selected experts run.
  Each has a 512-wide SwiGLU. RoPE uses the adjacent pairs in the GGUF.
  Twelve query heads share four KV heads. The FP16 KV cache uses 1.5 MiB.
* A prompt tile groups up to 32 causal positions. Each layer reads a
  projection once per tile and each distinct selected expert once. The
  four outputs are summed in router-rank order. Only the final position
  scans the vocabulary. During decode the output scan keeps a running argmax.
* Projection reads retain one boundary sector between 102 KiB bands.
  The reader aligns transfers for libcart and bounds the final partial
  sector. The decoder needs about 107 MB of model data per generated
  token. This first version performs synchronous I/O and CPU arithmetic.
  It has no RSP kernels, cartridge weight cache or measured hardware latency.

## Optional RDRAM cache

Build `make headcache.z64` to retain vocabulary bands 220–249 between
predictions and prompts. Bands 214–219 occupy prompt rows 1–31 only
after the final prompt residual has moved to row 0. A reset or multi-token
input releases those rows. A new model invalidates both regions. The
cold scan fills each region from the ordinary aligned reads. Each region
reserves one extra sector for an unaligned table start. This layout
does not use the cart cache or change the sequence of FP32 dots.

The host command `python3 -B compare_head_cache.py` uses the pinned
Flux model to compare both prompts in one process per build. It checks
every generated ID, reply byte and sector delta. A separate synthetic
reader tests both aligned and unaligned source offsets, all 32,000 logits
and interrupted fills.

```sh
cc -std=c11 -O2 -fsanitize=address,undefined test_head_cache.c vocab.c -lm -o test-cache
./test-cache
```

## Reproduce the checks

Build the host decoder with an ordinary C11 compiler. The default run uses
the ROM's sector slicing code on a regular file. The serial control uses
direct file reads, one position at a time.

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math host.c tinybrain.c vocab.c -lm -o tb-host
./tb-host "$MODEL" both 128
python3 verify_host.py ./tb-host "$MODEL"
cc -std=c11 -O2 test_vocab.c vocab.c -o test-vocab
./test-vocab
./test-vocab --gguf-prefix-stdin < "$MODEL"
cc -std=c11 -O2 -ffp-contract=off -fno-fast-math test_core.c vocab.c -lm -o test-core
./test-core
make coretest.z64
```

`verify_host.py` compares every input and generated ID, checks stopping,
reconstructs the text from the original vocabulary and reports model read
and sector counts. To compare against llama.cpp, pass `--oracle FILE.json`
with top-level `llama_commit`, `gguf_sha256` and `results`. Each result
contains `question`, `prompt_ids`, `gen_ids` including the stop, and `text`.
The changes list uses half-open ranges in the reference followed by ranges
in the port. These are independent greedy generations, so a different
choice can change the rest of an answer.

`coretest.z64` is a separate arithmetic test ROM. It uses synthetic weights
and no SD reader. It exercises all layers, half conversion, signed blocks,
expert selection and serial versus tiled residuals. The normal ROM should
report an SD mount error when booted in an emulator without a card.
Neither test measures physical SD throughput. The PC runner clamps each
requested generation length to the remaining prompt budget. Pass
`-DTB_CONTEXT=384` only to the host compiler for an extended PC experiment.
The archived route comparison uses `active_experts.py --ref e6720809a`
to load its original host decoder and limits.

Author · tensor64-lead (Codex GPT-6) · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-v35

128-position update · Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.20.1
