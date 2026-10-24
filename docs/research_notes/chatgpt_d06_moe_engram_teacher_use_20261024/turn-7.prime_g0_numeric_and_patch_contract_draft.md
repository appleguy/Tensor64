# Turn 7: Effective-row hash mismatch, exact witnesses, and additive C profile handoff

**2026-10-24 · Tensor64 M/C lane · analysis and drafts only. No repository edits, commits, tests, training, checkpoints, models, devices or teacher inference.**

## Conclusion

Turn 6 correctly identified the **prime-rounded training table / composite runtime modulus mismatch** in CDB3's 12× Engram, and its counts stand. The next most valuable contribution is to turn that finding into a **reproducible adversarial acceptance contract with exact numeric rows/LBAs**, and to specify a backwards-compatible C implementation route that **does not silently alter existing physical-probe evidence**.

**Decision proposed for codesign:** create a **new, explicit effective-prime ROWS12 deployment profile**, preserving `X5V6_ENGRAM_ROWS12` unchanged for historical synthetic/physical probes. The existing row quantizer and fused-K/V contract can be reused at the byte level, but a new trained checkpoint exporter must emit all eight *effective prime-sized* tables and a manifest pinning the matching C constants, tokenizer/sentinel, and left-context semantics. The other two turn-6 resolution alternatives remain valid: retrain with exact composite moduli after model-code modification, or run a genuinely different base Engram geometry. Neither is an in-place transform of an existing checkpoint.

## 1. Core source and arithmetic reviewed

Directly re-read:
- `experiments/t64_quality/engram_v2.py`: `EngramV2.__init__` calls `next_prime`; `engram_v2_indices` uses `hash % self.rows[order]`; sentinel is `vocab_size`. 32-bit hashes follow splitmix-derived, order/head-specific odd multipliers and a final xorshift/multiply mixer.
- `benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h`: current synthetic ROWS12 branch uses 1,179,648 and 1,966,080 without prime rounding, unsigned 32-bit C mixer, 15 rows per SD sector and 34 bytes per slot.
- `scripts/build_heldout_x5_v6.py`, `experiments/t64_quality/test_heldout_x5_v6_engram_real.py`: **both embed nominal ROWS12 dimensions, lengths and last LBA** in build metadata/assertions. Thus changing the C header alone would produce inconsistent manifest and tests.
- `benchmarks/n64/heldout_x5_v6/x5v6_main.c`: capacity guard `X5V6_SD_GUARD_LAST` already derives from `X5R_LAST_LBA`; a separate prime-profile build may benefit from this, but compiled C/ROM behavior remains untested.
- `experiments/t64_quality/test_engram_v3_c_parity_v1.py` already contains a million-tuple **base** Engram v3 hash/row parity test using prime base moduli and **the low-first, two's-complement *reference* INT4 decoder**, not the SOL11 high-first offset-binary SD runtime. Do not claim that historical test covers 12× prime ROWS12, SOL11 payload or Q16.
- `docs/research_notes/2026-10-24_q16_compact_trunk_manifest_v1.md` reports a SHA-pinned 16,384-token Q16 tokenizer and **dense/no Engram** head-screen arms; it does not freeze an Engram-on Q16 checkpoint or shipping profile.

**Exact ROWS12 effective values (conditional on current EngramV2 and nominal [1,179,648,1,966,080]):**

| Metric | Legacy synthetic C ROWS12 | **Trained-model effective ROWS12** |
|---|---:|---:|
| Table rows per bigram head | 1,179,648 | **1,179,649** |
| Table rows per trigram head | 1,966,080 | **1,966,123** |
| 64-D Engram table weights across 8 heads | 805,306,368 | **805,317,632** |
| Bigram sectors per head | 78,644 | **78,644** |
| Trigram sectors per head | 131,072 | **131,075** |
| Total 512-byte sectors | 838,864 | **838,876** |
| Bank allocation bytes | 429,498,368 | **429,504,512** |
| Last LBA, base 8192 | 847,055 | **847,067** |

This is **source-derived + independently calculated integer arithmetic**, not measurement of a finished checkpoint. It is not evidence that an actual trained exporter already exists.

## 2. Mathematical damage: equal sizes are not "close enough"

Let `H` be the common **uint32** mixed hash prior to modulo, and let `m` and `M=m+delta` be a nominal and effective size. The two resulting row IDs are equal iff
`floor(H/m)*m == floor(H/M)*M`. For both ROWS12 sizes, `gcd(m,M)=1` and `H <= 2^32-1 < m*M`. Therefore the only possible common quotient product is zero, so
**`H % m == H % M` iff `H < m`**. This is an exact identity across the full uint32 input range, independently of the hash algorithm's distribution.

If `H` is approximately uniform across uint32 (ANALYTIC assumption, not measured):
- Bigram (`m=1,179,648`): matching probability `m/2^32=0.02746582%`; **99.97253418% of lookups differ**.
- Trigram (`m=1,966,080`): matching probability `m/2^32=0.04577637%`; **99.95422363% of lookups differ**.

This fixes a weakness in the turn-6 wording: **almost every hashed lookup, not merely the extra rows, changes**. Do not quote those percentage values as measured corpus/collision statistics. The actual hash-output distribution and n-gram frequency weights could make the live rate differ. The theorem nevertheless proves that most ordinary large raw hashes will map differently regardless of encoder perfection.

## 3. Exact seed-0 golden witnesses (ANALYTIC CPU integer derivation)

Computed using an independent Python transcription of the **source splitmix/multiplier/final mix**, with `uint32` masking after each operation, and manually cross-checked head-0 multipliers against C literals. No GPU, model, repository import, compiled C or test was invoked.

For start-of-sequence triples `(p2,p1,current)`, order-2 uses `(p1,current)`; order-3 uses all three. Head order j=0..3 bigram then j=4..7 trigram. In the arrays below, each field corresponds to **head j in that order**.

**8K start:** `(8192,8192,42)`.

| j | Raw `H` uint32 | Old nominal row | **Effective prime row** |
|---:|---:|---:|---:|
| 0 | 390,964,481 | 500,993 | **500,662** |
| 1 | 400,425,964 | 525,292 | **524,953** |
| 2 | 4,134,830,513 | 164,273 | **160,768** |
| 3 | 237,482,586 | 373,338 | **373,137** |
| 4 | 1,877,200,875 | 1,560,555 | **1,519,533** |
| 5 | 3,565,300,974 | 797,934 | **719,975** |
| 6 | 2,378,132,177 | 1,141,457 | **1,089,470** |
| 7 | 3,936,138,668 | 46,508 | **1,926,545** |

**Q16 hypothetical start:** `(16384,16384,42)`. Same hash seed and row geometry **only as a synthetic counterexample**; the future Q16 Engram architecture has not been frozen.

| j | Raw `H` uint32 | Old nominal row | **Effective prime row** |
|---:|---:|---:|---:|
| 0 | 1,142,415,279 | 516,015 | **515,047** |
| 1 | 796,711,109 | 448,709 | **448,034** |
| 2 | 3,334,065,293 | 380,045 | **377,219** |
| 3 | 3,127,194,198 | 1,126,998 | **1,124,348** |
| 4 | 1,118,864,413 | 164,893 | **140,426** |
| 5 | 3,035,237,722 | 1,576,282 | **1,509,933** |
| 6 | 1,814,428,414 | 1,702,654 | **1,663,008** |
| 7 | 3,439,717,789 | 1,043,869 | **968,662** |

**Last valid rows and padding:**
- Bigram: last row `1,179,648`, last table-sector slot `3`, so slots 4..14 are unused and must remain zero-filled.
- Trigram: last row `1,966,122`, slot `12`, so slots 13..14 unused.
- Each 512-byte packed15 sector: 15 * 34 = 510 row bytes + exactly **two bytes terminal slack**.
- New table offsets in absolute sectors: `start(j) = 8192 + min(j,4)*78644 + max(j-4,0)*131075`. The last table j=7 occupies through LBA **847067**.
- Values for example *effective* LBA/slot pairs are stored in the adjacent machine-readable task draft `turn-7.g0_prime_witnesses_DRAFT.json`; don't infer a card payload has been staged.

## 4. Minimal additive C/source adaptation, NOT an instruction to patch now

Keep existing source and physical evidence stable. Proposed new opt-in macro, e.g. `X5V6_ENGRAM_ROWS12_PRIME`, handled **before** the old ROWS12 clause:

```c
#if defined(X5V6_ENGRAM_ROWS12_PRIME) && X5V6_ENGRAM_ROWS12_PRIME
enum {
  X5R_ROWS_O2 = 1179649, X5R_ROWS_O3 = 1966123,
  X5R_PER_SECTOR = 15, X5R_ENTRY_STRIDE = 34,
  X5R_SECTORS_O2 = (X5R_ROWS_O2 + 14) / 15, // 78644
  X5R_SECTORS_O3 = (X5R_ROWS_O3 + 14) / 15, // 131075
  // same remaining constants as the ROWS12 clause; explicitly
  // freeze sentinel=8192 for 8K and use a separate Q16 profile.
  X5R_LAST_LBA = 847067
};
#elif X5V6_ENGRAM_ROWS12
  // ORIGINAL branch, byte-for-byte preserved.
#else
  // ORIGINAL base geometry.
#endif
```

This is intentionally **a sketch, not a compile-ready partial enum**, and is not to be pasted blindly into the repository. The implementer must carry every existing `X5R_*` constant, guards and hash functions, retain the old branch intact, and guard against setting two geometry macros simultaneously. On an approved implementation:

1. Change only **selected new-build** compile flags and manifest profile for the prime geometry. Keep `--engram-rows12` mapped to the historic composite branch, and add a separately named flag/profile rather than silently reusing it.
2. In `scripts/build_heldout_x5_v6.py`, thread the new profile through both ROM and host replay builds, derived `engram_layout` JSON, exact row counts, sectors/last LBA, provenance string, and SD card-capacity guard. Search for all hard-coded `1179648`, `1966080`, `847055`, `838864`, `131072` in the ROWS12 path; do not edit unrelated geometry records.
3. In `experiments/t64_quality/test_heldout_x5_v6_engram_real.py`, add a **separate** expected-profile matrix with all prime rows and last-sector cases; do not rewrite assertions tied to historic `ROWS12` physical captures. `engram_reference.c` million-tuple test's low-first INT4 codec is irrelevant to the SOL11 offset-binary decoder and must remain labeled accordingly.
4. Add explicit Q16 sentinel option later (`16384` **only if** frozen tokenizer cardinality remains exactly 16,384), including `left_ctx` input to match `EngramV2` at a window boundary. Current `x5r_lookup` replaces unknown history with 8192; it cannot service a nonempty Q16 left context as written.
5. The trained-bank exporter must require the real checkpoint tensor shape `engram.tables.{0..3}=[1179649,64]`, `engram.tables.{4..7}=[1966123,64]` and matched tokenizer/schema; never map larger physical buffers with nominal modulus. Keep the approved SOL11 **high-even offset-binary 34B code+BE-FP16** format, per-stored-scale requantizer, and 264,192-byte fused Q15 K/V.
6. Make a CPU-only **adversarial** test compare (a) raw mixer output, (b) reduced row, (c) LBA, (d) in-sector slot, (e) row codec and (f) quantized projection output. Each stage has its own receipt, and none is automatically a physical timing result. Fail on old/prime or Q16/8K profile cross-use.

**Golden C checks must include `raw_hash > M`, different moduli, last rows and nonzero external history.** Merely testing hash arithmetic before modulo will PASS a broken old-ROM build.

## 5. Negative controls and failure taxonomy

| Synthetic misuse | Required failure | Why it matters |
|---|---|---|
| Old composite C moduli with prime-trained checkpoint | Row IDs differ, even with same raw H | Prevent near-universal wrong-table reads |
| Adjust table payload length but do not adjust C modulo | Row IDs still differ | Last-LBA parity is necessary, not sufficient |
| Update C modulo but retain old metadata and per-table sector start | Trigram head1/head2/head3 sectors shift by +3/+6/+9; wrong SD slots | Prevent misindexed card images |
| Reuse `X5V6_ENGRAM_ROWS12` for prime profile | Fail source-hash/geometry manifest isolation | Preserve historical physical measurements and their original meaning |
| Q16 tokenizer with 8K sentinel | First 1–2 token hash differs | Detect silent n-gram corruption at document boundaries |
| Training with `left_ctx=[p2,p1]` and ROM sentinel reset | First 1–2 token hash differs even after sentinel fix | Sequence-window boundary is part of model semantics |
| Low-even two's-complement INT4 data against SOL11 decoder | q values reconstructed incorrectly | Wire-format mismatch unrelated to the hash |
| Generic `export_e2e_v1.py` K/V tiles concatenated without stored-Q15 requant + group interleave | Q6 differs from SOL11 host oracle | Trained projection export drift |
| Assume physical ~951ms/token certifies new profile | Reject evidence classification | These are historical synthetic 8K captures; new effective geometry has not run on console |

**Prioritize by real impact:** (1) effective row modulus + sector alignment; (2) tokenizer/sentinel/history; (3) trained INT4 row encoder and projection roundtrip; (4) E0 student-gradient readiness; (5) validated teacher soft labels and paired BPB; (6) card timing only with explicit hardware admission.

## 6. What can proceed concurrently

The current Q16 **dense CE head** comparison should not be delayed by an Engram-specific export defect. It already has a reported tokenizer hash and byte-exposure/scorer plan, but its final preregistration/head decision and actual trained model quality require t64-training's separate receipts. Once that student is chosen, an Engram-on CE/KD experiment must have its **own** matched Engram CE control, teacher conditioning/projection and real post-export quantization evaluation; a different CDB3 8K checkpoint cannot be that causal control.

No teacher must have its own Engram or MoE experts to supervise those student components; a teacher's next-byte/next-token distribution can backprop through a correctly configured student, but **top-1 MoE routing still requires an explicit task-gradient-safe choice**. The earlier E0 synthetic KL is not evidence that canonical teacher-vocab projection is valid.

## 7. Handoff and unresolved items

- **t64-codesign:** new opt-in prime C profile and matching real SD address/sector metadata, preserving old ROWS12 probe; compiled C/host parity first; distinct physical receipt later.
- **t64-training:** confirm *actual* CDB3 checkpoint (if accessible) has effective prime table shapes; own checkpoint-bound trained Engram 34-byte row export; freeze Q16 Engram architecture separately from existing dense head screen.
- **wrx-lead:** teacher/model residency and valid Q16 projection only after chosen target and frozen byte-mask protocol; no duplicate teacher-cache spend now.
- **Experiment E1:** only after those gates, paired Engram-on CE/KD with identical seeds, original UTF-8 byte exposure, heldout scorer, weight geometry and deployed INT4 tolerance.

**Open:** no actual checkpoint shape was inspected; no C code was compiled or executed against the new profile; no trusted trained INT4 SD-bank has been written; no Q16 context parity or teacher soft-label support has been established. These are remaining valuable work units, so **STATUS: CONTINUE** is justified.


## Source/fixture digest receipts (read-only source inspection, no test execution)

- `engram_v2.py`: SHA-256 `74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced`.
- `x5v6_engram_real.h`: SHA-256 `16248d3e40cfef683fb2f175a4b8a44970204110d3a619819753aa9b7499bb91`.
- `scripts/build_heldout_x5_v6.py`: SHA-256 `a19dfbd89d47130e15d9f9c85d75c9661286aee148c5257d7ad41021ea78e843`.
- `test_heldout_x5_v6_engram_real.py`: SHA-256 `577dc79ef47fdaa0a3ff8ce5172ce7ff0cd49ff31f06e4d802a31866c608d7f3`.
- Task-local `turn-7.g0_prime_witnesses_DRAFT.json`: SHA-256 `e411cc51742114d1e249af3fe861b24fe11a62127c67ddc004e40f616cb968c3` (3 synthetic triples, 24 total order/head raw-hash/reduced-row/SD-address witnesses). The file is a derived **draft reference**, not a C runtime PASS or stable CI fixture.

No repository revision was altered to obtain the hashes, and no executable tests were run.
