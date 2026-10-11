# Tensor64 Ultra: Engram external-memory store and held-out token-trace replay

**2026-10-11. Increment 5 implementation and matched host-side lookup study.**

## Executive decision

Advance a **sparse exact-key factual store + resident membership index**
alongside, **not in place of**, learned Engram. The current direct
two-sector-per-token unfiltered lookup would create needless SD traffic.
On actual T64-CS token-ID validation traces, a **128 KiB Bloom presence
filter + 256-sector (128 KiB) LRU** reduced logical cold sector fetches
dramatically without losing a single stored-key match. However, two
fetches can still occur at p99. A **strict one-read/token** policy caps
the logical p99 to one sector but drops 11–20% of otherwise retrievable
records in the sampled distributions. No language-model-quality result
exists yet, so this policy is experimental.

## Implementation

- `experiments/t64_quality/engram_store.py`: deterministic bigram and
  trigram slot addressing compatible with T64-CS `ngram_slot_ids`
  32-bit multiplicative XOR law, versioned 512-byte-sector binary
  format, 64-bit BLAKE2b key fingerprint to reject wrong-key hash-slot
  collisions, CRC32 payload guard, sparse builder, atomic host export,
  fail-closed read-only sector file adapter.
- `experiments/t64_quality/engram_replay.py`: read-only sampling of
  contiguous uint16 token spans, without crossing sampled-window
  boundaries; simulated 0/16/64/256-sector LRU, miss/hit accounting,
  optional warm second pass, held-out source-specific reports, hypothetical
  cold miss latency scenarios, and one-read/token routing ablation.
- `experiments/t64_quality/engram_bloom.py`: serialized CRC-protected
  5-probe Bloom index with deterministic 64-bit key hashing. The filter
  indexes **accepted** exact keys; absent keys can be rejected before
  SD access, with zero Bloom false negatives for the built key set.
- Host tests: `test_engram_store_replay.py` and `test_engram_bloom.py`
  exercise slot parity, record integrity, collisions, empty sectors,
  atomic export/reopen, LRU replay, corruption, one-sector budget,
  false-negative protection, deterministic sampling, and evaluation.

**Payload warning:** Host payloads are 256 deterministic meaningless
bytes per record to stand in for a 256-dimensional INT8 representation.
They are **not learned Engram embeddings**. The sector includes a
16-byte header and 240 spare bytes. A 256-dimensional FP16 learned
vector requires 512 payload bytes and **cannot share a single
512-byte sector with a 16-byte record header**. Native deployment must
choose INT8/other compression, split metadata/values, or read >=2
sectors; train for that quantization to avoid quality regressions.

The logical full table for 524,287 slots per head and two heads spans
`(1 + 2*524287)*512 = 536,870,400 bytes` (~512 MiB).
A sparse host file saves local blocks for unused entries; this does not
promise 512 MiB SD-file physical allocation can be skipped on FAT.

## Real token provenance

Read only the existing, separately produced Mac Pro T64-CS
`train_fineweb.bin`, `train_tinystories.bin`,
`train_instruct.bin` and matching `val_*.bin` uint16 memmaps.
Each source: **32 disjoint 1024-token training windows** and
**8 disjoint 1024-token held-out validation windows**.
The tokenizer in the active training data and repository is
byte-for-byte identical (SHA256
`1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`).
The JSON evidence holds aggregate metrics, sample hashes, and no
raw user text or copied token sequences.

Machine-readable replay:
`2026-10-11_engram_presence_one_read_replay.json`
(contains all 0/16/64/256 cache sizes, 32/64/128 KiB Bloom variants,
and bigram/trigram-priority single-fetch variants).

Build: **196,224** gram occurrences, **118,114** distinct accepted
records, **67,844** duplicate insertion attempts and **10,266**
colliding insertion attempts. Collisions count attempts, not
unique rejected keys; the first inserted key wins. Accepted hit
coverage should not be confused with factual accuracy.

## Results: holdout retrieval and storage traffic

| Domain | Matched keys / 2 requested | 256-sector LRU, no filter (SD sectors/token) | 128 KiB Bloom + 256 LRU (sectors/token) | Logical fetch reduction |
|---|---:|---:|---:|---:|
| FineWeb | 22.50% | 1.8173 | 0.3759 | 79.3% |
| TinyStories | 52.43% | 1.7613 | 0.7934 | 55.0% |
| Instruction | 33.56% | 1.6197 | 0.4547 | 71.9% |

The accepted-key match count stayed identical with Bloom in all
three distributions. **All unbounded variants still had p99=2
sector fetches/token**. "Cache hit" means a cached *raw sector*,
including empty/wrong-key sectors; it is not a retrievable-memory hit.

The 32 KiB Bloom was substantially oversaturated for 118k
distinct keys and allowed many false-positive fetches. The 128 KiB
variant was a better lookup-cost/memory trade here; no N64
CPU hashing cost or actual SD tail latency was measured.

### Hard cap: at most one uncached sector per token

128 KiB Bloom + 256-sector LRU, bigram-first:

| Domain | Mean SD sectors/token | p99 | Retained stored-key matches |
|---|---:|---:|---:|
| FineWeb | 0.3229 | 1 | 88.94% |
| TinyStories | 0.5653 | 1 | 80.48% |
| Instruction | 0.3640 | 1 | 86.09% |

Trigram-first was modestly worse by *count of stored-key matches*
on all three held-out samples, but that **does not establish** which
retrieval helps answer quality more. Bigram entries may merely be
common. Capped policy may skip an informative trigram. It preserves
the hot 256-token neural attention path and uses no mandatory SD
reads on a Bloom-negative token; Bloom-negative false misses
would be correctness faults.

## RDRAM charge and throughput caveat

- A 128 KiB Bloom plus 256 * 512-byte resident sectors = **256 KiB**
  payload memory, *before LRU pointers, alignment and native overhead*.
- Prior shared-two-KV-head/Top-2 analytical margin of ~1.961 MiB
  drops to ~**1.711 MiB** when conservatively charging both; this is
  after the separate provisional **512 KiB safety headroom**.
- Primitive-measured PI frontier ~11.98 MB/s and analytical Top-2
  stream ~9.247 MB/token imply **>=772 ms/token PI-only floor**,
  excluding CPU/RSP and SD. Thus target 1.5 tok/s is already
  unattainable for that specific unmodified Top-2 streaming plan.
- Cold-read latency scenarios stored in JSON are **hypotheses**, not
  timing measurements. No p99 SD milliseconds or generation tokens/s
  can be honestly claimed from this host replay.

**Architecture boundary:** This offline sparse exact-key factual store
is **not equivalent** to a co-trained dense hashed Engram embedding
table. A learned collision-bucket embedding can be meaningful even for
grams absent from the sparse key inventory, so dropping it based on
Bloom-negative membership could harm the neural model. Keep sparse
factual retrieval and learned hashed embeddings as separate ablations.
Do not fuse these dummy vectors into Ultra.

## Next high-value increments

1. Train/freeze an INT8-compatible small Engram table or retrieval
   adapter on identical datasets and compare factual answer accuracy,
   instruction NLL, hallucinations and generation examples. No active
   training jobs may be interrupted.
2. For the 1-read budget, compare answer quality of bigram-first,
   trigram-first, dual-read and no-memory before choosing a policy.
3. Audit SD file LBA safety and physical layout, cartridge streaming
   overlap, binary fixture checksum verification, and SC64 command
   completion. Collect attributable p50/p95/p99 **physical** SD
   measurements using verified scratch media only.
4. Implement native bounded cache + Bloom on N64 with measured CPU
   hashing, DMA and RDRAM high-water. A 128 KiB filter is a hypothesis,
   not a proved hardware allocation.
5. Replay longer, truly distinct held-out training/evaluation
   distributions and quantize/cache routing under domain shift.
6. Rerun the architecture Pareto model only with verified physical
   costs, trained quality and the itemized RDRAM ledger.

**No console SD read/write or reboot, production tape work, GPU
training start/stop, or unrelated source changes were performed.**
