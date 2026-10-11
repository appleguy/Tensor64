# Q1 RDRAM follow-on: eight-increment plan and five-increment execution

**Date:** 2026-10-11
**Lane:** H (Hardware Execution), M (Memory Architecture)
**Repository:** Tensor64, clean `main` only
**Baseline:** `cba6a2aef66b094bbcb4edad88f6d28e246a027d`

## Decision and exact scope

Implement increments 1–5 before changing learned model weights or introducing approximate token selection. The previous revision successfully streamed a tied LM head but left libdragon's heap unrestricted, had only **3.591 MiB** of measured unused resident cache in Ares, could not associate the old physical SRAM with the staged ROM, and delivered about **0.308 tok/s in Ares**. The main goal is safe Device-1 ownership, **at least 4.0 MiB unused headroom in the Q1 headless profile**, and attributable reproducible output. Preserving the existing packed-weight layout and first reference tokens is a hard constraint.

### Increment ledger

| Increment | Scope | Acceptance | Execution |
|---|---|---|---|
| **I1: hard bank fence** | Cap libdragon's `sbrk` ceiling at `0x80400000`, update heap-stat total, recheck every token | Heap cannot grow through the Device-1 stream slabs | **Implemented, commit `0aad58f`.** Guard reads `__heap_top` and confirms <= Device-1 boundary. Depends on installed libdragon ABI; reviewed exported `sbrk` disassembly. |
| **I2: Q1 fixed-window memory** | Shrink runtime KV context from 128 to 80 positions for fixed prompts + 64 generations; shrink local arena from 512 to 384 KiB; optional headless console | 4 MiB free resident-cache headroom **measured after Q1 initialization** with buffer slabs still reserved | **Implemented, commit `dfc70df`.** Q1 default headless (`Q1_HEADLESS=1`); `Q1_HEADLESS=0` retains historical display mode. Runtime checks prompt+generation capacity. Ares heap break `0x800B7000` and **4,514,816 B (4.3057 MiB)** unused outside slabs. |
| **I3: ROM safety and token correctness** | Validate 64 MiB cartridge limit, T64TOK1 56-byte header, magic, version and section bounds; remove assumptions of contiguous embedding rows | Real packed-model regression passes; reject malformed headers | **Implemented, commit `3d641de`.** Host test reads every tokenizer entry and selected embedding tiles. |
| **I4: instrument and maintain streaming pipeline** | Count actual submitted PI bytes separately for embedding, matrix streaming, LM head and tokenizer; retain alternating buffers and DMA/RSP overlap | Accounted bytes match pack and no dynamic memory returns | **Implemented, commit `12e797e`.** At generated step 0: **2,048 B embedding, 14,310,400 B matrix, 2,097,152 B head**, tokenizer 48 B. **Not a proven throughput speedup**; performance remains limited by bandwidth and RSP. |
| **I5: reproducible identity and golden verification** | Content-derived ROM build ID, build-stamp invalidation, verifier that rejects stale captures, golden token comparison, emulator and (only if safe) real hardware | Ares ROM-ID match, >= 8 exact reference tokens, aligned arena/heap, correct PI counts; physical claims require their own verified ID | **Implemented and tested; fifth commit includes `derive_q1_rom_build_id.py`, `verify_q1_arena_run.py` and regression tests.** Recorded 18/18 token match in attributable Ares smoke. A complete 64-token Ares run passed its own runtime/identity checks; all 64 generated token IDs matched an independently rebuilt pre-arena Ares ROM. |
| **I6: LM-head bandwidth reduction** | Compare a trained factorized head, vocabulary shortlist with calibrated fallback, and optional conditional exact second pass | Measure loss/perplexity and 64-token exact-vs-approximate accuracy on all three prompts; aim for <=512 KiB head bytes/token | **Planned, not implemented.** Re-training/re-export should be done in a separate model lane. The current tied head needs 2,097,152 B each generated token; any naive skip is a quality-changing approximation. |
| **I7: resident expert-cache architecture** | Design 1.07 MiB Device-1 hot expert space with deterministic LRU, cache coherency, replacement DMA, and stable eviction receipts | No overlap/fragmentation, observed hit rate and saved PI bytes across held-out traces; model choices remain quality-gated | **Planned, not implemented.** Must not steal the two 1,431,040 B DMA slabs or stack reserve. |
| **I8: hardware co-design throughput** | Evaluate coalesced and overlapped PI batches, RSP kernel/epilogue improvements, FFN alternatives, and native SC64 timings | Report validated hardware build-ID, throughput and overlap; preserve speed-change debugging invariant, target 1–2 tok/s | **Planned, not implemented.** No physical throughput extrapolation from Ares. |

## Reproducible observed memory map

- `get_memory_size()` requires an 8 MiB Expansion Pak.
- Static local allocator: 393,216 B capacity; **376,064 B sliced**, with no explicit dynamic allocations in Q1.
- Device 1 slab 0: `0x80400000`, 1,431,040 B.
- Device 1 slab 1: `0x8055D600`, 1,431,040 B.
- Remaining Device 1 cache: 1,070,080 B before `0x807C0000`; upper 256 KiB reserved for stack safety.
- Ares after Q1 initialization: libdragon heap break **`0x800B7000`**, new hard heap limit **`0x80400000`**.
- Unused address space after both streaming slabs are reserved: **4,514,816 B = 4.3057 MiB** in headless mode; **not** 4.3057 MiB of already populated expert weights.
- Video-enabled Q1 profile and any future longer context have not been shown to meet the 4 MiB free-cache threshold.

## Verification evidence

**Build and host regressions**

```sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
./scripts/check_upstream_main_only.sh
export N64_INST=/Users/tech/.local/share/n64-toolchain
export PATH="$N64_INST/bin:$PATH"
make -C benchmarks/n64 MODEL_HARDWARE_TELEMETRY=1 MODEL_T64_Q1_DECODER=1 ROM_TARGET=t64_q1
python3 benchmarks/n64/test_t64_q1_arena_layout.py
python3 -m unittest discover -s benchmarks/n64 -p 'test_derive_q1_rom_build_id.py'
python3 -m unittest discover -s scripts -p 'test_verify_q1_arena_run.py'
python3 -m unittest scripts.test_sc64_capture_status
```

The build includes `ROM_BUILD_ID=t64rom1:9ecfede83a68f02a139a1d02` in the current tested model/source configuration. Changing Q1 code, the packed model, Q1 prompt, headless setting, or specified PI profile changes the ID, and `write_build_config_stamp.py` now includes it in rebuild decisions. The ID is not a cryptographic signature of the final ROM, but is a deterministic compile input embedded in the ROM and emitted by the Q1 guest.

**Attributable Ares smoke result**

Log: `/tmp/ares_runs/q1-increment5-provenance-20261011/q1-increment5-provenance-20261011.log`.
Verifier JSON: `/tmp/t64_q1_increment5_verification.json`.
The verifier matched one unique embedded ROM identity, verified heap and stream-slab ownership, checked the exact PI byte counts at steps 0 and 1, and found **18/18** generated tokens identical to the earlier captured Q1 golden run. The 18-token run was a partial smoke. A separate full 64-token Ares run completed with STATUS passed and SAVE_DMA_COMPLETE DONE. All 64 tokens matched the pre-arena Ares reference (git 5a318a9), while only 20/64 matched the old physical telemetry capture. The same physical discrepancy appears in the original pre-arena Ares build, demonstrating that the allocator migration did not introduce this numerical difference. Runtime token rate was around **0.308 tok/s in Ares**; the remaining 1–2 tok/s objective requires increment 6+ architectural optimization.

**Physical N64 acceptance is still OPEN.** The previous staged SC64 ROM returned a direct-boot configuration but the AUX reboot did not acknowledge, and the captured SRAM belonged to the old decoder. The HIL harness marked it `user-supplied-unverified`; a telemetry CRC by itself does not establish ROM identity. Do **not** assert physical execution or 64/64 correctness until a subsequent successful reset/power-cycle produces a new SRAM log with an exact matching `t64rom1:<24 hex>` ID and fresh `T64BENCH,RDRAM_ARENA` telemetry. Avoid hot upload/forced reset if other agents use the console.

## Engineering caveats

1. `__heap_top` and `__heap_total_size` are exported by the currently installed libdragon binary, and its disassembled `sbrk` compares growth against `__heap_top`. This pinned-library contract must be retested whenever the N64 toolchain/library revision changes.
2. Q1 headless intentionally avoids framebuffer allocation and VI scanout, so comparisons to other video-active calibration baselines require matching profiles.
3. Q1_MAX_CTX=80 is correct for the three fixed prompts and 64 generated tokens, but is not a universal conversational-context limit. Increasing generation/prompt lengths requires revisiting memory accounting and the runtime capacity check.
4. The ROM head is bit-exact, not compressed. Nominal per-generated-token matrix+LM transfer is **16,407,552 B**, plus **2,048 B** for tiled token embedding and tiny tokenizer DMA. PI wait times and head/RSP can overlap, so do not sum wait and compute counters as disjoint portions of elapsed time.
5. Preserve production Tape 3, running GPU inference services, and other unrelated repository work. No broad allocator changes in `bench.c` benchmark suites or permanent changes to libdragon internals.

## Full 64-token Ares semantic differential

On 2026-10-11, the latest Q1 ROM executed all 64 story-generation tokens and completed with valid arena, headroom, PI-byte and build-identity evidence. A separate scratch directory held an **unaltered original pre-arena** build from git commit 5a318a9, compiled against the **same packed model** and installed N64 toolchain. Their Ares-generated token IDs agreed at all **64/64** positions. The previous physical SRAM golden agreed with each of those Ares runs at only **20/64** positions, with first divergence at step 19. Therefore this is a pre-existing emulator-versus-physical execution discrepancy, **not a semantic regression introduced by increments I1-I5 or the original arena refactor**.

Latest log: /tmp/ares_runs/q1-increment5-full64-20261011/q1-increment5-full64-20261011.log
Original (5a318a9) log: /tmp/ares_runs/q1-prearena-5a318a9-full64-20261011/q1-prearena-5a318a9-full64-20261011.log
Runtime-integrity JSON: /tmp/t64_q1_full64_self_consistency.json

Ares token rate: approximately **0.308 tokens/sec** in the new fully streamed implementation. The earlier pre-arena pinned implementation has different transfer/residency semantics and therefore is **not** a comparable streaming-throughput benchmark. Physical N64 speed and new-ROM numerical parity **remain unverified** pending acknowledged reset and a fresh unique ROM-ID-matched capture. No physical throughput claim is made.
