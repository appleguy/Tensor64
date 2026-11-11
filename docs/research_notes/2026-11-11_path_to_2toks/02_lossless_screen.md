# Phase 2 addendum — exact trained-weight lossless transport screen

## What was actually tested

**HOST-MEASURED BYTES:** the current trained physical-counter ROM `f0678839` was read in memory and SHA-bound to both its build manifest and the counter run's `inputs.json`. No ROM, model, private source file or binary capture was copied into the repository. `scan_lossless.py` parsed all five T64MOE01 cores, ten shared records and all ten experts per layer, then scanned each code matrix in its actual paired-centered layout. It excluded the core-4 USB gap, retained all existing scales and norm/step values, and checked zlib compression/decompression equality on **56,480 tiles of 1,024 bytes**. This is a host correctness/size result, not N64 execution or quality evaluation.

Only one expert per layer belongs in a token's chain. Results therefore report the sum of per-layer best or worst expert choices and a clearly hypothetical uniform-expert mean. No observed route distribution is assumed. Index storage is four bytes per tile plus a terminal offset, rounded to 64 bytes per matrix. Encoded tile payloads round to 16 bytes, and final code/index extents round to 64 bytes. Uncompressible zlib tiles fall back to their original code payload. All fixed matrix scales and norm/step storage remain charged.

The current active logical chain is **13,786,880 B**. There are **1,886,080 B** of unused core padding explicitly excluded from claimed savings.

## Results

| Format / evidence | Best-route B/token | Uniform-expert mean B/token | Worst-route B/token | Worst-route reduction |
|---|---:|---:|---:|---:|
| Independent 1 KiB zlib tiles, roundtrip checked — HOST bytes | 11,626,944 | 11,732,768 | **11,802,176** | **14.395599%** |
| Three-bit index with four-bit escapes, matrix top-seven codebook — ESTIMATED encoded size | 11,739,392 | 11,779,961.6 | **11,813,952** | **14.310185%** |
| Ideal memoryless nibble entropy, no directories/padding/decoder — ESTIMATED diagnostic | 10,557,096.970 | 10,654,553.177 | **10,719,611.762** | **22.247733%** |

The escape calculation includes a separately allocated 64-byte codebook per matrix but has **not** implemented or verified an encoder/decoder. It provides a plausible bounded-alphabet design target, not measured compressibility on an RSP. The entropy row is not a universal lower bound: exploiting correlations can beat a memoryless model, while real bitstreams and decoding constraints add costs. Zlib is a concrete size screen, not an appropriate N64 kernel recommendation or proof that no other codec can do better.

For the zlib sizes, conservative fixed-offset packed slots reserve the largest shared record plus the largest expert record across all layers: **1,193,536 B/slot**. Three slots free **555,456 B** before decoder scratch and tables. This uses worst-case slot extents, not the average compressed token size. The exact twenty per-load values are stored in `lossless_tick_input.json`; Phase 3 prices them directly rather than substituting a generic 0.75 ratio.

## Consequences for the plan

Lossless packing of the existing model is worth a bounded kernel feasibility experiment, but the simple formats tested do **not** provide the traffic of an ideal three-bit representation. Neither model quality nor quantized arithmetic changes if a future codec restores the exact current packed bytes and scales. Conversely, ordinary Q3 changes the weights and needs the quality experiments in Phase 4.

The screen is already complete, so the next useful unchanged-model experiment is **an exact decoder plus one representative streamed paired GEMV tile**, tested first against the host oracle and then in a separately authorized console session. It must charge decoder instructions, SP DMA, scratch, codebooks and index accesses. Re-running general compression on the padded ROM would add little information. A throughput claim requires the Tick byte/decode frontier and measured kernel service; compression percentage alone is insufficient.

For the first quality-risk arm, retain attention in Q4 and quantize only shared/routed FFN codes to Q3. The computed geometry is **748,160 shared B + 372,480 selected-expert B per layer = 11,206,400 B/token**, with **774,144 B** released from three encoded slots before new overhead. This is less traffic reduction than Q3-everywhere and must be priced separately. It does not reduce the total count of learned parameters.

## Reproduction

From `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 docs/research_notes/2026-11-11_path_to_2toks/scan_lossless.py
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 docs/research_notes/2026-11-11_path_to_2toks/scan_lossless.py --tick-input-from docs/research_notes/2026-11-11_path_to_2toks/lossless_screen.json
```

The first command reproduces `lossless_screen.json` on stdout and emits short progress lines on stderr. The second reproduces `lossless_tick_input.json` without reading the ROM again. To verify the stored scan exactly:

```sh
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 docs/research_notes/2026-11-11_path_to_2toks/scan_lossless.py | python3 -c 'import json,sys; assert json.load(sys.stdin)==json.load(open("docs/research_notes/2026-11-11_path_to_2toks/lossless_screen.json")); print("exact host scan reproduced")'
```

Source definitions: `scripts/x5v6_moe.py:code_bytes,scale_bytes,validate_group`; `benchmarks/n64/g3_champ16k_runtime_v1/pack_paired_gemv.py:pack_matrix`; `resident_tail_manifest.py:matrix_ranges,describe_group`; private current-build `manifest.json:asset_layout,geometry,g3_runtime.trained_export`. Script and derived JSON are public study outputs; the model data remain at their original paths.
