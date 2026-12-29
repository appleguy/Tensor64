# TinyBrainBot v6 Think on Nintendo 64

The development ROM runs a 12-layer Mixtral decoder on the VR4300 and RSP.
It stages data from SD into cartridge SDRAM and uses PI to transfer it to RDRAM.
**V8** is the default weight mix for
the [v6 Think model](https://huggingface.co/nkthebass/tinybrainbot-360m-a75m-v6-think/tree/97075ade5107b384c1587ae6365dc40ecb754d72).
The V stands for the attention value projection. All twelve of those matrices
come from the publisher's Q8_0 release. Everything else comes from Q4_K_M.

## Build the planned reader

Run `make check-plan` here to check the [committed schedule](../tinybrain_staged_native/development/v6/bundle.json)
without linking. Plain `make` uses that schedule for an initial SDK link on
mac.local, then re-solves with the actual symbol addresses before the final link.
Set `T64_PLAN` to a specific solved bundle to link it directly.
The mixed v6 reader uses the deployed packed image and its declared cartridge
layout. The GGUF controls below have a different storage layout.

To search again in the Tensor64 workspace, use a fresh output directory.
The solver needs the project calibration files, Python environment and build hosts.

```sh
make solve-link T64_PLAN_OUT="$PWD/solve-$(date +%Y%m%d-%H%M%S)"
```

The first link supplies addresses. The planner selects transfers, code pages
and buffers against those addresses before the final link. This builds a ROM
without deploying it. The default bundle targets the installed step5r2 image
with phase 4 enabled during the LIST session. For an ordinary clock target
use `make T64_SD_PROFILE=ordinary` or set the same option on `solve-link`.
The default search offers both receive rates and observes transfer boundaries.
The development seed uses scheduled Q6. An unconstrained
`make solve-link` ranks decode time first. It can propose the scheduled Q6
kernel from a matched comparison, then re-solves with the new program sizes
and addresses. Set `T64_HEAD_STRIP=stock` or `T64_HEAD_STRIP=scheduled` to
force a kernel. To test placement, use `T64_STEP5_BANK=2` or `T64_STEP5_BANK=3`
for a bank move, or `T64_STEP5_OFFSET=0x800` for a secondary landing shift
with the KV address held fixed. Choose one placement option at a time.
The [measured choices](../tinybrain_staged_native/development/v6/measurements.json)
cover one question. The planner tries compatible measurements in order, skipping
changed plans, then uses modeled prices if none match. For a measured candidate
the SDK writes `build/measurement.json` on the build host. A different linked
image makes the timing stale. Changing the linked symbols or turning off
observation preserves compatible issue and kernel options as an unmeasured
starting point. `make T64_OBSERVE=0` automatically re-solves and relinks.
Use `T64_PLAN_OUT` to select a fresh directory outside the default `build/`.
The [deployment binding](../tinybrain_staged_native/v6_decision_inputs.json)
specifies ordered startup reads, including repeated vocabulary blocks.

## Build the standalone GGUF controls

Use a libdragon installation with FatFs and libcart. Build in this directory
with `N64_INST` set to the toolchain prefix.

| Build | ROM | Model path | Bytes |
| --- | --- | --- | ---: |
| `make -j4 tinybrain_v8.z64` | `tinybrain_v8.z64` | `/T64/TB360V8.GGUF` | 239,386,336 |
| `make -j4 tinybrain.z64` | `tinybrain.z64` | `/T64/TB360.GGUF` | 408,867,040 |
| `make -j4 headcache.z64` | `headcache.z64` | `/T64/TB360.GGUF` | 408,867,040 |

The last two targets use the original Q8_0 file. Each reader needs
8 MiB of RDRAM and a contiguous FAT or exFAT file accessible through libcart.
The file opens read-only. The reader checks its size, model metadata, all
122 tensor entries and the vocabulary index. Neither plain publisher file
fits the V8 reader. To change paths, rebuild with `make -B tinybrain_v8.z64 V8_MODEL_PATH=...`
or `make -B tinybrain.z64 MODEL_PATH=...`.

## Try V8 in memory on Linux

Use the original [Q4_K_M](https://huggingface.co/nkthebass/tinybrainbot-360m-a75m-v6-think/resolve/97075ade5107b384c1587ae6365dc40ecb754d72/tinybrainbot-360m-a75m-v6-think-Q4_K_M.gguf)
and [Q8_0](https://huggingface.co/nkthebass/tinybrainbot-360m-a75m-v6-think/resolve/97075ade5107b384c1587ae6365dc40ecb754d72/tinybrainbot-360m-a75m-v6-think-Q8_0.gguf)
paths as `$Q4` and `$Q8`. The exporter needs Python with Linux
`os.memfd_create`, `/proc/self/fd`, `zhash` on PATH and llama.cpp's
`gguf` Python package (installed or available under `~/llama.cpp/gguf-py`).

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math -DTB_V8 \
    host.c tinybrain.c vocab.c -lm -o tb-v8-host
python3 -B export_v8.py "$Q4" "$Q8" --run ./tb-v8-host both 128
```

The exporter checks both release digests against the pins in
`weight_pair.py` and `active_experts.py`. It uses `weight_mix.mixed_models`
to retain the Q4_K_M metadata, update types and offsets, and assemble the
unchanged tensor payloads in a 239,386,336-byte anonymous memory file.
Allow space for this image alongside the memory-mapped inputs. The reader
seeks through the image, so `--run` passes a descriptor path as its first
argument and closes the exporter’s handle after the child exits.

Without `--run`, stdout carries the binary GGUF in chunks of up to 1 MiB.
To check the byte count without saving the image, run
`python3 -B export_v8.py "$Q4" "$Q8" | wc -c`. The exporter has no card
or file installation step. `python3 -B test_export_v8.py` checks the mix and
stream on small synthetic records without the publisher files.

Use `--stream-native` to emit the same native GGUF without assembling the
image in an anonymous file. This mode verifies both publisher pins and
validates the full output layout first, then writes the header and unchanged
tensor bytes from the source mappings in chunks of up to 1 MiB. It needs the
GGUF reader and `zhash`, and can run without Linux `memfd_create`.

```sh
set -o pipefail
python3 -B export_v8.py "$Q4" "$Q8" --stream-native | zhash -
```

The stream is 239,386,336 bytes. Its zhash for the pinned inputs is
`443144f66687c37b1ca8efe9a84718955bebccbe8b55a51cf8198251118e80b9`.
`--stream-native`, `--run`, and `--stripe32` are separate modes. Only
`--stripe32` writes the `V8S1` layout tag.

## Use the ROM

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

* **V8** uses Q6_K for the tied 32,000 × 768 table, Q8_0 for V, and Q4_K
  for Q, K, attention output and expert gate/up. Expert down projections
  use Q6_K in zero-based layers 0, 3, 6, 9, 10 and 11 and Q4_K elsewhere.
  The Q4_K expert dots quantize inputs to signed eight-bit codes per
  256 values and combine integer sums with FP32 scales. Dense Q4_K
  projections use FP32 inputs.
* **Q8 control** uses Q8_0 throughout the table, attention projections
  and all experts. Each group has 32 signed codes and one binary16 scale.
  See the upstream [block layout](https://github.com/ggml-org/llama.cpp/blob/79513e8fbb9d1d668b5d5f085789576aa077b061/ggml/src/ggml-common.h)
  and [Mixtral model](https://github.com/ggml-org/llama.cpp/blob/79513e8fbb9d1d668b5d5f085789576aa077b061/src/models/llama.cpp).
* Both keep FP32 router and normalization weights, softmax and residuals.
  Four of 24 experts run per layer and position. Each has a 512-wide
  SwiGLU. RoPE uses adjacent pairs. Twelve query heads share four KV heads.
  The FP16 KV cache uses 1.5 MiB at 128 positions. V8 appends the current
  key and value before computing attention for each group of three query
  heads. The Q8 control processes each head separately.
* A prompt tile groups up to 32 causal positions. Each layer reads a
  projection once per tile and each distinct selected expert once. The
  four outputs are summed in router-rank order. Only the final position
  scans the vocabulary. During decode the output scan keeps a running argmax.
* Projection bands hold up to 102 KiB of useful bytes. The reader retains
  a shared boundary sector, aligns transfers for libcart and bounds the
  final partial sector. I/O is synchronous. The CPU does the arithmetic
  without an RSP kernel or cartridge weight cache. File sizes, successful
  links and host comparisons establish no console timing or answer quality.

## Optional RDRAM cache

The Q8-only `make headcache.z64` retains vocabulary bands 220–249 between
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

The host defaults to Q8_0 when compiled without `-DTB_V8`. Both host builds
use the ROM's sector slicing code on a seekable file. The final argument
`serial` selects direct file reads and one prompt position at a time.
For scalar attention on V8, also compile with `-DTB_SCALAR_ATTENTION`.

```sh
MODEL="$Q8"
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math host.c tinybrain.c vocab.c -lm -o tb-host
./tb-host "$MODEL" both 128
./tb-host "$MODEL" sky 1 serial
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

V8 export and reader guide · sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.23

Planner entry · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
