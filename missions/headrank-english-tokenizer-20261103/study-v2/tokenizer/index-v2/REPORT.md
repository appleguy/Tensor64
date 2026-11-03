# Optional merge-index v2: bounded HOST correction

V1 multiplied the packed left/right token pair and then masked its low bits. At the tested capacities this left inadequate mixing from the left ID and produced long probe chains. V2 applies three xor-right-shifts and two wrapping uint32 multiplications before masking. Only the optional index layout and corresponding lookup hash change. Training, token IDs, merge ranks, byte pieces, controls, decoder, base map and text ABI are unchanged.

The version contract is `contract.json`; `hash_lookup_v2.c` is a proposed C lookup. Its arithmetic has no division or 64-bit operations. Target compilation, VR4300 multiply latency and PI/cache behavior have not been measured. The routine assumes accessible validated arrays; it does not implement cartridge transfers, caching, framing or allocator policy. There is no N64 speed or residency claim.

## Probe distributions and export sizes

Every source merge pair was queried once for the hit distribution. Misses use 16,384 deterministic distinct absent ordinary-ID pairs per candidate. This sample is not exhaustive, adversarial or representative of generated text. p95 uses nearest rank. A probe is a slot read, including the terminating empty slot for a miss. Merge-record reads and PI costs are separate and unmeasured.

| Candidate | Occupancy | V1 hit mean / p95 / max | V2 hit mean / p95 / max | V1 miss mean / p95 / max | V2 miss mean / p95 / max | Index bytes | Deployed assets |
|---|---:|---:|---:|---:|---:|---:|---:|
| english_ascii_8192_uncapped | 49.347% | 21.394 / 91 / 318 | 1.480 / 4 / 17 | 20.623 / 103 / 323 | 2.431 / 7 / 26 | 65,536 | 199,602 |
| english_ascii_12288_uncapped | 37.173% | 19.303 / 81 / 278 | 1.299 / 3 / 13 | 10.960 / 61 / 281 | 1.751 / 5 / 16 | 131,072 | 340,392 |
| english_ascii_16384_uncapped | 49.673% | 24.879 / 111 / 340 | 1.496 / 4 / 20 | 20.888 / 109 / 344 | 2.451 / 7 / 23 | 131,072 | 418,691 |
| english_ascii_24576_uncapped | 37.337% | 25.905 / 117 / 383 | 1.297 / 3 / 12 | 14.442 / 82 / 384 | 1.753 / 5 / 16 | 262,144 | 712,865 |
| english_ascii_32768_uncapped | 49.837% | 34.398 / 152 / 620 | 1.503 / 4 / 26 | 31.308 / 174 / 622 | 2.536 / 8 / 34 | 262,144 | 882,424 |
| english_ascii_16384_cap48 | 49.673% | 24.831 / 111 / 339 | 1.504 / 4 / 20 | 20.840 / 108 / 342 | 2.459 / 7 / 22 | 131,072 | 418,573 |

Capacities, 32-bit slots and asset totals are identical to v1. A deployment uses one optional index version; preserved evidence does not require loading both. Version metadata must be charged if embedded in a runtime package. Decoder pieces and workspace estimates are unchanged. Fewer probes cannot be converted directly into N64 time: the hash adds arithmetic, and cache/PI costs are unknown.

## Independent actual-binary validation

Serialized v2 indices were reread and searched through both an independent Python binary lookup and the compiled C routine. Both matched every expected merge rank/result and every sampled miss, with identical probe counts. C hash values matched on all query pairs and seven boundary vectors. Every index rebuilt byte-identically.

The independent heap BPE encoder now calls the actual compiled C binary index for every adjacent-pair lookup instead of a pair dictionary. Each of six candidates matched Rust token IDs on the original 158 fixtures / 35,904 bytes, all 444 assistant development messages / 153,850 bytes and all 439 eligible user development messages / 101,662 bytes. Shared-byte decoder output was exact. All 14 unsupported/reserved rejection checks passed. Results include separate hit/miss and combined probe distributions for these actual encoding workloads.

The same corpus and all v1 coverage/quality limitations apply. No fitting, GPU work, corpus generation, quality evaluation or physical test occurred. This repairs an export implementation issue; it does not justify replacing rank-128/16K. Preserve the v1 report and cite this append-only correction for v2 index behavior.

## Reproduction and preservation

Run the existing tokenizers Python environment on `validate_index_v2.py --run <private-run01> --source <original-candidate-jsonl> --output <new-private-directory> --report-dir <new-report-directory>`. Outputs are write-once. The script checks every member of the v1 manifest, reuses all six native candidates, then requires identical hashes for every original run file and every preexisting top-level tokenizer file. Source SHA256 remains `33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94`.

`results.json` pins source scripts, compiler/library, manifests, six original tokenizers, all source assets and new indices. Private outputs contain learned index arrays; tracked code/results contain no raw corpus, learned pieces or merge records. C is HOST compiled with strict warnings, not target compiled or timed.

## V2 index identities

| Candidate | SHA256 |
|---|---|
| english_ascii_8192_uncapped | e80b4414f2c047cfcd48911ab9fcaf8f185591a8270ca409ad644d1b87be5214 |
| english_ascii_12288_uncapped | 229a7b533cfa374283c6b353d76aa84ca187288b24072768dbe4aa13ad80080e |
| english_ascii_16384_uncapped | e45a5409c87097c38985110ad805d3e29a5aec8e18ac1d3ba3b09666a07f134d |
| english_ascii_24576_uncapped | 89b6b32b02ff7b826cf8fa606aea19bc5dc3904aab9249b58d5dfb3109522eb8 |
| english_ascii_32768_uncapped | fd32638ef81a531760f28d78184662e40fd8c3aed042e2e73066b25a702daa12 |
| english_ascii_16384_cap48 | f999ed3cfe76765603c9b86129071f589187b4d3404a7e6bcaecfddd68745b1c |
