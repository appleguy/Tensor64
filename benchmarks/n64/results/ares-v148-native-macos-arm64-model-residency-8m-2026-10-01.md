# Ares model residency capture — 8 MiB + Expansion Pak

- Ares: v148; native macOS/arm64 host
- RDRAM: 8,388,608 B; Expansion Pak: True
- ROM: `tensor64-bench-model-residency-v2-2026-10-01.z64`; 3,424,256 B; SHA-256 `5b27fb13d66e88f7335806f6373b5a7d810d161bb429c29b1db7a30d46a1694d`
- Pack: `tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin`; 2,073,808 B; SHA-256 `c0bbc02e60985b978beaf982ba1661d58706d0ca89290a3b6dedf27c2258015e`
- Ares CLI settings: `Input/Defocus=Block, Nintendo64/ExpansionPak=true`
- ROM capture log: `ares-v148-native-macos-arm64-model-residency-8m-2026-10-01.log`; SHA-256 `3714d976da4cb7fd0e41ad43e33de4ada311200c504d40ddae97ee14b62c47fd`

## Loaded one-format image

The ROM loaded and validated the 52-tensor v2 hybrid seed-42 pack. It contains 2,000,384 INT8 codes, 61,440 FP32 row scales, and 6,656 FP32 norm bytes. The pack manifest identifies checkpoint `85944315fb2b750ae868a07af7fb3648f9461f4b0b65327f18933f05f27477eb`, tokenizer `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`, and dataset manifest `f646d42e4fe9004b0c2217d3ee1474cecf975fc9e745efb1e8c846f0ef0348ef`.

The loader reads the file directly into its final 16-byte-aligned RDRAM buffer. On-ROM validation checked tensor identities and shapes, bounded/non-overlapping ranges, alignment and zero padding, finite FP32 values, positive finite scales, and the symmetric INT8 code range. Each tensor view points into that buffer; no second payload copy is made.

## Resident-memory measurement

- Simultaneously requested pack, tensor descriptors, FP32 KV state, FP32 convolution history, prompt IDs, activations, logits, and RSP buffers: **2,257,008 B**.
- FP32 KV state: 131,072 B; convolution history: 4,096 B; auxiliary buffers: 45,952 B, including the 2,048-byte INT16 RSP weight tile.
- libdragon system heap: 3,011,984 B used of 7,967,784 B; 4,955,800 B free after the reservation. Heap use grew by 2,257,144 B from the pre-load baseline; the requested allocations account for 2,257,008 B of that growth.
- Ares guest-counter time to read the pack: 18,728,859 ticks (0.400 s); to validate it: 8,792,213 ticks (0.188 s). These are emulator guest counters, not physical N64 or SummerCart64 throughput measurements.

The planned FP32 state/workspace is a memory reservation for the first decoder design, not an executed decoder or a process-wide peak. `sys_get_heap_stats` reports available heap; this report does not count the separately linked code/data/BSS image as heap. The benchmark ROM also retains its measurement-instrument allocations, so this is a conservative instrumented-ROM fit check.

## Interpretation and next gate

The one-format pack plus planned runtime state and workspaces fit the 8 MiB Ares memory map with 4,955,800 B of heap remaining after all listed allocations. This closes only the resident-buffer allocation gate. It does not show that the N64 decoder computes correct logits or tokens, establish a real-console memory map, or measure usable token throughput.

Next: connect this pack to a one-token hybrid decoder, compare logits and generated tokens against the host INT8 reference, and then repeat the resident measurement with the decoder's actual allocations. Calibrate physical N64 + Expansion Pak + SummerCart64 separately if that hardware is available. Keep the architecture and runtime choice open.

## Reproduction

Build from the repository root with:

```sh
make -C benchmarks/n64 \
  N64_INST=/Users/tech/.local/share/n64-toolchain clean

make -C benchmarks/n64 \
  N64_INST=/Users/tech/.local/share/n64-toolchain \
  MODEL_WEIGHTS_FILE=results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin
```

Launch the preserved ROM from the repository root with:

```sh
/Applications/Ares.app/Contents/MacOS/ares \
  --setting Input/Defocus=Block \
  --setting Nintendo64/ExpansionPak=true \
  benchmarks/n64/results/tensor64-bench-model-residency-v2-2026-10-01.z64 \
  > benchmarks/n64/results/ares-v148-native-macos-arm64-model-residency-8m-2026-10-01.log 2>&1
```

No line containing `warning` was found in the capture: True.
