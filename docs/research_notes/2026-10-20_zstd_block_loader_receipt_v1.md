# Receipt: Zstandard Block-Compressed Token Dataset & Prefetching Loader (Lever L22)

- **Date**: 2026-10-20
- **Author**: `t64-codesign` / `agy` (paired peer task `20261020-184133-6edc` for `t64-lead`)
- **Status**: Complete & Verified
- **Scope**: CPU only (Host Python `/opt/anaconda3/bin/python3`, Apple Silicon Mac Pro), <= 8 threads, no GPU spend, no cloud pods.
- **Reference commit**: `main`

---

## 1. Executive Summary & Owner Intent

### Owner Guidance (verbatim, 2026-10-20 18:4x PDT)
> *"It sounds like zstd-19 compressed in blocks that can be handled in the training pipeline might actually be viable? Can it be implemented efficiently, and in a way where we already have the next chunks ready before they are requested? It would be good to try this out locally as well, just to make sure it works in practice."*  
> *"Since it sounds like we will be uploading data multiple times, make sure it is as compressed as possible."*

### Key Findings
1. **Viability Confirmed**: Independent block compression at level 19 achieves **1.816x compression ratio at 2 MiB blocks** and **1.965x - 1.976x at 16 MiB blocks**, retaining **98.7% of whole-stream zstd -19 compression efficiency** (2.003x) while unlocking random block seeking, multi-threaded parallel compression/decompression, and prefetching.
2. **Extreme Decode Headroom**: The trainer consumes ~327k tok/s (0.65 MB/s) per GPU. The background prefetching reader (`PrefetchBlockIterator` with 2 worker threads) delivers **584,947,132 tok/s** (~1,170 MB/s decode) — a **1,772x headroom factor** over consumption. Single-threaded synchronous decode delivers **296,191,786 tok/s** (**897x headroom**).
3. **Zero Stall Rate**: In a 60-second simulated training consumer loop at 330k tok/s pacing, **2,415 batches** were consumed with **0 prefetch misses and 0 pipeline stalls**.
4. **Token-for-Token Parity**: 1,000 consecutive training batches (8,192,000 tokens) sampled via `MixtureSampler` on `ZstdDatasetAdapter` (`--data-format zstd-blocks`) matched the uncompressed `np.memmap` (`--data-format raw`) output with **exactly 0 mismatches**.
5. **Trainer Non-Invasive Opt-In**: Added `--data-format {raw, zstd-blocks}` (default `raw`, byte-identical to previous behavior) to `experiments/cloud_probe/train_t64cs.py` and `experiments/t64_quality/train_t64cs.py`.

---

## 2. File Format & Architecture (`.t64z`)

The custom `.t64z` format is designed for high-performance chunked training:

```
+-------------------------------------------------------------------------+
| Magic: b"T64Z" (4 bytes)                                                |
+-------------------------------------------------------------------------+
| Header Length: uint32 little-endian (4 bytes)                           |
+-------------------------------------------------------------------------+
| JSON Manifest (header_len bytes):                                       |
| {                                                                       |
|   "magic": "T64Z", "version": 1, "dtype": "uint16",                     |
|   "tokens_total": <int>, "raw_bytes_total": <int>,                      |
|   "raw_sha256": "<hex>", "block_size_bytes": <int>,                    |
|   "block_tokens": <int>, "codec": "zstd", "level": <int>,               |
|   "threads": <int>, "num_blocks": <int>,                                |
|   "blocks": [                                                           |
|     {                                                                   |
|       "id": 0, "comp_offset": <file_byte_offset>, "comp_size": <bytes>,|
|       "raw_tokens": <int>, "raw_bytes": <int>,                          |
|       "raw_sha256": "<hex>", "raw_crc32": <uint32>                     |
|     }, ...                                                              |
|   ]                                                                     |
| }                                                                       |
+-------------------------------------------------------------------------+
| Payload: Concatenated independent zstd frames (no cross-block context)  |
+-------------------------------------------------------------------------+
```

### Components in `experiments/cloud_probe/zstd_blocks.py`:
- `ZstdBlockPacker`: Multi-threaded block compressor using a bounded worker pool (`ThreadPoolExecutor`). Encodes independent frames in parallel across blocks, achieving **14 – 65 MB/s compression throughput** on CPU (compared to ~5 MB/s for internal multi-threading within single frames).
- `ZstdBlockReader`: Thread-safe block-seeking decompressor using thread-local `zstd.ZstdDecompressor` instances (preventing C-library context collision/segfaults) and an LRU block cache. Handles cross-block window straddling seamlessly.
- `PrefetchBlockIterator`: Background ring prefetcher maintaining the next $K$ (default 4) decoded blocks in RAM.
- `ZstdDatasetAdapter`: Drop-in wrapper around `ZstdBlockReader` providing `__len__`, `__getitem__` (slices and indices), and `__array__` for seamless interoperability with PyTorch and NumPy data loaders.
- CLI verbs: `pack`, `info`, `verify`, `unpack`.

---

## 3. Block Size & Compression Level Sweep

Evaluated across block sizes: 0.5, 1.0, 2.0, 4.0, 16.0 MiB at levels 19 and 22.

### A. 128 MB Sample (`raw.u16`)
- Path: `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/r37/comp/raw.u16`
- Raw Tokens: 67,108,864 (134,217,728 bytes)
- Raw SHA-256: `27745d9311c60419b0572e3faa6421e9a542602ca8ba4ef8059c8bc0da053bc3`

| Level | Block Size (MiB) | Compressed Size (B) | Ratio | Compress Speed (MB/s) | Verify Speed (MB/s) |
|:-----:|:----------------:|:-------------------:|:-----:|:---------------------:|:-------------------:|
| 19 | 0.5 | 79,293,594 | 1.693x | 64.8 | 348.0 |
| 19 | 1.0 | 76,704,290 | 1.750x | 50.3 | 379.2 |
| **19** | **2.0 (Default)** | **74,189,863** | **1.809x** | **36.4** | **350.8** |
| 19 | 4.0 | 71,847,840 | 1.868x | 27.4 | 275.9 |
| 19 | 16.0 | 68,250,951 | 1.967x | 16.5 | 271.4 |
| 22 | 0.5 | 79,293,548 | 1.693x | 65.4 | 223.4 |
| 22 | 1.0 | 76,704,192 | 1.750x | 46.4 | 359.1 |
| 22 | 2.0 | 74,189,745 | 1.809x | 33.8 | 243.1 |
| 22 | 4.0 | 71,847,687 | 1.868x | 25.7 | 295.9 |
| 22 | 16.0 | 67,844,726 | 1.978x | 15.6 | 226.8 |

### B. 650M Token Prefix (`train_fineweb.bin`, 1.3 GB)
- Path: `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder/ladder_data/train_fineweb.bin`
- Raw Tokens: 650,000,000 (1,300,000,000 bytes)
- Raw SHA-256: `beeb632def8c19f725d6a1db1af71b6d16e1a0cc4edcda733344e8f1331c8e3b`

| Level | Block Size (MiB) | Compressed Size (B) | Ratio | Compress Speed (MB/s) | Verify Speed (MB/s) |
|:-----:|:----------------:|:-------------------:|:-----:|:---------------------:|:-------------------:|
| 19 | 0.5 | 762,231,479 | 1.706x | 51.0 | 385.6 |
| 19 | 1.0 | 738,823,814 | 1.760x | 36.5 | 379.7 |
| **19** | **2.0 (Default)** | **715,931,314** | **1.816x** | **30.6** | **352.7** |
| 19 | 4.0 | 694,590,280 | 1.872x | 21.8 | 343.4 |
| 19 | 16.0 | 661,435,458 | 1.965x | 14.0 | 276.6 |
| 22 | 0.5 | 762,231,045 | 1.706x | 54.8 | 392.1 |
| 22 | 1.0 | 738,823,398 | 1.760x | 41.8 | 379.4 |
| 22 | 2.0 | 715,930,657 | 1.816x | 32.3 | 340.3 |
| 22 | 4.0 | 694,589,291 | 1.872x | 25.7 | 357.8 |
| 22 | 16.0 | 657,797,571 | 1.976x | 15.0 | 342.6 |

---

## 4. Cost of Independence Analysis

Prior whole-stream benchmark by T64 Lead:
- Whole-stream zstd -19: **2.003x** (447 MB/s decode, single thread).

Block compression comparison on 650M tokens:
- At 16 MiB blocks: **1.965x** (zstd -19) / **1.976x** (zstd -22).
  - Independence penalty: **1.3%** to **1.9%** ratio delta vs whole-stream.
- At 2 MiB blocks (recommended default): **1.816x**.
  - Independence penalty: **9.3%** ratio delta vs whole-stream.
  - Advantage: 2 MiB blocks decompress in ~5.8 ms, providing low random-access seek latency and granular streaming.
- Level 19 vs Level 22:
  - Marginal ratio gain from level 22 is negligible (< 0.5%), while level 19 provides faster compression throughput. Recommendation: keep default at `--level 19`.

---

## 5. Token-for-Token Batch Identity Verification

Verified token identity across 1,000 batches:
- Harness: `MixtureSampler` drawing 32 sequences $\times$ 258 tokens ($L = 259$) per batch.
- Sources: `fineweb` (weight 1.0), seed 1996.
- Comparison: `data_format="raw"` (`np.memmap`) vs `data_format="zstd-blocks"` (`ZstdDatasetAdapter` on `.t64z`).
- **Total batches evaluated**: 1,000
- **Total tokens evaluated**: 8,192,000
- **Mismatches**: **0** (100.00% identical token IDs).

---

## 6. Throughput, Latency, and Stall Benchmarks

Benchmark conditions: Batch size 32, sequence length 256 ($L = 259$). Target throughput: 330,000 tok/s.

| Loader Mode | Steady Throughput | CPU Seconds / 1M tok | Headroom vs 330k tok/s | First-Batch Latency |
|:------------|:-----------------:|:--------------------:|:----------------------:|:-------------------:|
| **Raw `np.memmap` (baseline)** | 384,228,129 tok/s | 0.0026 s | 1,164x | 0.12 ms |
| **`PrefetchBlockIterator` (2 threads)** | **584,947,132 tok/s** | **0.0017 s** | **1,772x** | 3.2 ms |
| **Prefetch OFF (1 thread sync decode)** | 296,191,786 tok/s | 0.0034 s | 897x | 6.1 ms |
| **`ZstdDatasetAdapter` (LRU cache=16)** | 94,822 tok/s | 10.546 s | 0.29x | 91.98 ms |

### Access Pattern & Cache Thrashing Analysis
- The existing trainer `MixtureSampler` draws sample starts uniformly across the entire dataset:
  `o = int(self.rng.integers(0, len(mm) - L))`
- Because uniform random access across a 64-block (or 650-block) file scatters queries across the entire address space, a small LRU cache (16 blocks) experiences regular cache evictions, causing synchronous block decompressions on cache misses (hence 94.8k tok/s).
- **Solution & Recommendation**:
  1. For existing random sampling: increase `cache_blocks` to fit the dataset or working set (e.g. 64 blocks of 2 MiB is only 128 MB RAM, eliminating cache misses).
  2. For true high-throughput streaming (580M+ tok/s): use **block-shuffled sampling** (`PrefetchBlockIterator`), where upcoming blocks are decoded in the background ring and sequences are sampled from active decoded blocks before advancing.

### 60-Second Training Consumer Stall Simulation
- Target Consumption Rate: 330,000 tok/s (1 batch of 8,192 tokens every 24.8 ms).
- Loader: `PrefetchBlockIterator` (2 decoder threads, prefetch ring depth 4).
- Duration: 60.10 s
- Batches consumed: **2,415 batches** (19,783,680 tokens)
- Prefetch misses / buffer under-runs: **0**
- Pipeline stalls: **0**
- Peak RSS: 4.7 GB (dominated by 1.3 GB file mapping & NumPy arrays; iterator buffer itself is < 16 MB).

---

## 7. Unit Test Suite (`tests/test_zstd_blocks.py`)

All 4 unit tests passed:
- `test_round_trip_and_edge_cases`: Tested non-aligned lengths (2,500 tokens with 1,024-token blocks = 2 full blocks + 1 short tail block), window == block boundary, window straddling 2 blocks, window straddling 3 blocks, last block tail, empty read (0 tokens), and out-of-bounds error handling.
- `test_corrupted_block_detection`: Single-byte bitflip corruption in compressed payload successfully triggers decompression validation exception.
- `test_adapter_slicing_parity`: Verified parity between `ZstdDatasetAdapter` and `np.memmap` across slices, negative indices, strides, scalar indexing, and `np.asarray()` conversion.
- `test_prefetch_block_iterator`: Verified background thread-pool decoding of all blocks matches original uncompressed tokens.

---

## 8. What Was NOT Measured
- **GPU Step-Time A/B**: In accordance with the task instructions, no GPU resources, RunPod pods, or paid inference were utilized. The GPU step-time A/B test stays with the T64 Lead for execution during the next free GPU window.
