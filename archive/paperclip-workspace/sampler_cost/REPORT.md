# Integer sampler v0: implementation and VR4300 cost

Implemented in `sampler_v0.{h,c}`, with `test_sampler_v0.c`. No allocation, floating-point arithmetic, vocabulary-sized mask, ROM build, SC64 access, GPU job or WRX80 action. Canonical Tensor64 files were read only.

**Worst-case code-path estimate: 144.706 ms/token at V=16384, k=40, W=64, n=3, or 33.389% of the supplied 433.4 ms/token baseline.** This is a conservative, explicitly assumed CPU/cache model, **not measured VR4300 latency or a hard hardware upper bound**. Exact hardware cost cannot be established by host tests. The comparable V=8192 estimate is 73.928 ms. Do not describe these numbers as physical timing.

## Numerical and history contract

- Repetition uses `max(INT32_MIN, score - penalty_q6)` once per distinct token observed in the last W tokens. It handles negative scores and overflow. This is an **additive logit penalty**, not the common sign-dependent multiplicative repetition factor. Quality studies must match this rule or translate/tune the penalty; a factor such as 1.2 is not directly interchangeable.
- No-repeat 3/4-gram builds a 128-slot open-addressed multimap from complete n-grams wholly inside that same history window. Slots store history indices, not lossy fingerprints. Query compares all n−1 prefix tokens and bans every matching successor. Multiple successors and hash collisions are handled; a hash collision cannot itself ban a token. Entries are rebuilt, so expired n-grams disappear. This is windowed no-repeat, not unbounded sequence history.
- Top-k uses a min-heap whose root is the worst candidate. Ties retain lower token IDs. Its size is min(k, eligible tokens). Integer temperature weights approximate exp(−delta/T) with a 16-entry Q16 exp2 LUT and the rational log2(e) approximation 369/256. Exponents use floor in Q4; tail weights round down to zero. This approximation is deterministic and requires quality validation; it is not float-softmax equivalence.
- `xorshift32` advances once per nontrivial draw. Seed zero maps to 0x6d2b79f5. Multiply-high maps the PRNG output into the cumulative weights without an unbounded rejection loop. It introduces small finite-grid bias; it is not a claim of mathematically exact categorical sampling. Heap traversal order, LUT, truncation and RNG are part of the v0 numerical ABI.
- `select()` does not append history. Observe every prompt token, then select → observe for each generated token. History keeps the newest W≤64 tokens; vocab is 1..16384. No eligible token returns UINT32_MAX, requiring an explicit stop/EOS policy. Scores are const and remain unmodified.
- flags=0 reduces to the exact current `t64_argmax_q6` loop, including the null/empty sentinel and lowest-ID tie behavior. Independently zero penalty, n=0, k=0 or temperature=0 disable their corresponding effect. k=1 is greedy over the eligible, adjusted scores. Flags need not be disabled to retain history.

**Scale-aware temperature:** current `e2e_core.c` uses `logit = score * q.scale / 64`. The caller must convert desired T to `temperature_q6 = round(64*T/q.scale)`, and additive logit penalty P to `round(64*P/q.scale)`. T=0.7 does **not** generally mean 45 score units. Conversion may use floating point outside the selection path. If scale changes per token, call `sampler_v0_set_score_units()` before selection; it preserves history and PRNG state. Its constant work is covered by the fixed scan allowances. Other config fields are immutable after init. Temperature range is 1..65535 score units; reject an unrepresentable desired scale rather than silently clamping. T=0 means greedy. The decoder must wire this conversion before a packed ABI is promoted.

## State

Host `sizeof(sampler_v0)=1148`, `sizeof(config)=20` (Apple Clang 21, arm64). The C compile-time assertion enforces ≤4096 bytes on every compiler.

| Component | Bytes |
|---|---:|
| Config | 20 |
| PRNG state | 4 |
| History, 64 × uint16 | 128 |
| Hash slots, 128 × uint16 | 256 |
| Sorted sparse adjustments, 64 × 4 | 256 |
| Heap, 40 × 8 | 320 |
| Weights, 40 × uint32 | 160 |
| History count plus final alignment | 4 |
| **Total mutable state / scratch** | **1148** |

The immutable LUT adds 64 bytes of rodata. No VLA, recursive call or dynamic allocation is used. A separate 512-byte engineering allowance for target call frames gives 1724 bytes including LUT, below 4 KiB; this allowance is not a measured MIPS stack high-water. Caller-owned score input is 4V bytes and already belongs to the head, not new sampler state. Each table row below charges the whole fixed struct, even when a lever uses fewer fields.

## Count model: auditable source bounds, not measured instruction counts

The table counts conservative **upper bounds on scalar integer primitives per generated token**, from the loops in this source. A primitive is an arithmetic, compare, bitwise, index or scalar move operation. Memory transfers are counted separately, scalarized (a candidate struct copy is two word transfers each way). Bounds include loop control, sparse lookup and adverse tie comparisons. They are not exact optimized MIPS instruction counts. No target toolchain was available on PATH; no MIPS binary or target disassembly was produced.

For W=64 let S=W(W−1)/2=2016. Each selected token includes one `observe()` in enabled rows; disabled row is the legacy selection loop only.

| Source block | Integer primitive bound O | Transfer bound M | Why bounded |
|---|---|---|---|
| `greedy` | 8V+32 | V+8 | One score scan, worst branch updates |
| `observe`, Q | 8W+32 | 2W+8 | Shift at most W−1 history entries |
| Sorted adjustment preparation, R | 32W+12S+32 | 8W+4S+8 | At history item i, sorted search plus shifts covers ≤i elements; conservative per-element allowance |
| Hash preparation/query, H | 128+B(16+8p)+8S_B+B(20+8p+8W)+32 | 128+4B+S_B+B(8+2p+2W)+8 | p=n−1, B=W−n+1, S_B=B(B−1)/2; all inserts collide, query visits all B slots, prefix compares p tokens and marking scans up to W adjustments |
| Enabled greedy score scan | 32V+512 | 4V+128 | Merge sorted adjustments while scanning; skip bans; compare eligible maximum |
| Penalty arithmetic | 12W | 0 | At most W unique IDs; saturating subtract |
| Top-k scan + draw, k≤40 | 224V+4096 | 64V+1024 | At most five sift edges per candidate (heap depth ≤5); ≤32 primitive and ≤10 transfer allowance per edge, plus ≤64 primitives / 14 transfers for scan, root compare and writes; 4096/1024 covers ≤40 weights, best search, draw and setup |

Compositions:
- repetition: enabled scan + R + penalty arithmetic + Q.
- n-gram alone: enabled scan + R + H + Q.
- top-k alone: top-k scan/draw + Q.
- combined: top-k scan/draw + R + H + penalty arithmetic + Q.

Some adverse bounds cannot occur simultaneously (e.g. an all-zero history maximizes collision count but has one unique adjustment). Summing them intentionally overestimates worst-path work. Increasing-score input can force top-k replacement for nearly every vocabulary token; root rejection is much cheaper in typical data. No average-case prediction is claimed.

For the assumed 93.75 MHz CPU, estimated cycles are:

```text
C = 3*O + 2*M + 37*D + 8*U + 40*(V/4 + 72)
D = 40 for top-k rows, else 0
U = 81 for top-k rows, else 0
ms = C / 93750
share = 100*ms / 433.4
```

3 cycles per source primitive is an analyst allowance for lowering/branches/delay slots and 2 per memory transfer allows load dependencies. The 40-cycle per 16-byte cold score line plus 72 state lines is an **assumption**, not a measured RDRAM miss penalty. It does not bound pathological repeated direct-map conflicts, TLB faults, interrupt/service work, code-cache refill or DMA contention. LUT/cache effects are absorbed in the allowances. 40 divisions and 81 multiply stalls are overcharges: not every candidate needs a divide; constant multiplies may become shifts/adds. The NEC manual documents DIVU 37, MULTU 5 and DMULTU 8 cycles; 8 is charged for all multiplies to allow the uint64 multiply-high expression. These terms intentionally overcount any overlap with the primitive allowance.

| Lever | Vocab | Integer primitives ≤ | Memory transfers ≤ | State bytes | Estimated cycles | ms/token | % of 433.4 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Disabled / greedy | 8192 | 65,568 | 8,200 | 1,148 | 297,904 | 3.178 | 0.733% |
| Subtract penalty, W=64 | 8192 | 290,240 | 41,616 | 1,148 | 1,038,752 | 11.080 | 2.557% |
| No-repeat 3-gram, W=64 | 8192 | 340,720 | 52,571 | 1,148 | 1,212,102 | 12.929 | 2.983% |
| No-repeat 4-gram, W=64 | 8192 | 340,628 | 52,488 | 1,148 | 1,211,660 | 12.924 | 2.982% |
| Top-k 40 + temperature | 8192 | 1,839,648 | 525,448 | 1,148 | 6,656,768 | 71.006 | 16.383% |
| All three, n=3, k=40 | 8192 | 1,917,936 | 544,987 | 1,148 | 6,930,710 | 73.928 | 17.058% |
| All three, n=4, k=40 | 8192 | 1,917,844 | 544,904 | 1,148 | 6,930,268 | 73.923 | 17.056% |
| Disabled / greedy | 16384 | 131,104 | 16,392 | 1,148 | 592,816 | 6.323 | 1.459% |
| Subtract penalty, W=64 | 16384 | 552,384 | 74,384 | 1,148 | 1,972,640 | 21.041 | 4.855% |
| No-repeat 3-gram, W=64 | 16384 | 602,864 | 85,339 | 1,148 | 2,145,990 | 22.891 | 5.282% |
| No-repeat 4-gram, W=64 | 16384 | 602,772 | 85,256 | 1,148 | 2,145,548 | 22.886 | 5.281% |
| Top-k 40 + temperature | 16384 | 3,674,656 | 1,049,736 | 1,148 | 13,292,288 | 141.784 | 32.714% |
| All three, n=3, k=40 | 16384 | 3,752,944 | 1,069,275 | 1,148 | 13,566,230 | 144.706 | 33.389% |
| All three, n=4, k=40 | 16384 | 3,752,852 | 1,069,192 | 1,148 | 13,565,788 | 144.702 | 33.388% |

The table is **total selection cost**, not measured incremental overhead. Subtracting the model's disabled 16K row gives a model-only incremental estimate of 138.383 ms (31.930% of the supplied baseline) for the worst combined row. The 433.4 ms baseline is supplied by the issue and was not remeasured or independently traced in this slice.

## Recommended packed ABI

Serialize fixed-width fields explicitly; do not persist raw compiler structs or pointers.

| Field | Proposed contract |
|---|---|
| sampler_version | 0 for this exact arithmetic, tie, heap and RNG contract |
| lever_flags | uint32 bit 0 additive repetition; bit 1 no-repeat; bit 2 top-k |
| W | uint8, 0..64; recommend 64 |
| n | uint8, 0/3/4; recommend 3 |
| k | uint8, 0..40; trial 20 and 40, default 40 pending G2-A results |
| initial_seed | uint32, explicit per sequence; record normalized seed |
| penalty_score_units | int32 nonnegative, once per distinct recent token; value needs quality tuning |
| temperature_score_units | uint16, 0 greedy, otherwise 1..65535 after scale conversion |
| max_new_tokens | caller/decoder uint16, recommend 64; sampler does not enforce generation length |
| no_eligible_policy | decoder enum: stop or designated EOS; do not bypass no-repeat silently |

For resumable replay, also serialize mutable rng, recent history in oldest-first order and count. Hash/heap/adjustments/weights can be rebuilt. Packed ABI integration must settle the per-token head scale conversion; the supplied source is a host-compilable reference, not a wired decoder change. It does not implement min-p (top-k is the requested alternative).

## Verification and next consumer

Acceptance build: `cc -O2 -Wall -Werror test_sampler_v0.c sampler_v0.c` passes; the executable was placed under NVM scratch rather than leaving `a.out` in the output directory. Additional M2-specific ASan/UBSan build uses `-mcpu=apple-m2 -Wall -Wextra -Wconversion -Werror`; it passes. Host target: Apple M2 Ultra, 24 physical/logical cores, arm64 Darwin; Apple Clang 21. CPU-only tests, no accelerator use.

Coverage:
- 1000 random score vectors at each V=8192 and V=16384 against a separate exact transcription of current `t64_argmax_q6`, with injected ties; retained history does not change disabled behavior.
- Hand-checked additive/negative/saturation, n=3/4, all-banned, eviction, k=1, k>vocab, equal-weight seeded draw, temperature and extreme-score cases.
- 6000 steps against an independent brute-force history/penalty/ngram oracle, plus a forced 62-entry hash cluster.
- 4000 top-k membership/replay cases, every k=1..40, score immutability and a 200-token combined seeded sequence.
- Invalid config, null/empty input, range limits and seed-zero normalization.

The M2 assembly contains integer `udiv` and `umull` in the selection/draw path; no scalar floating arithmetic is present. This verifies host code generation only. Target compiler instruction counts, target stack usage and console cache/timing validation remain unperformed by design. A future authorized integration can time S_ARGMAX separately and tune the heap/temperature implementation if the conservative bound is too expensive.

## Source provenance and delivery cursor

- Read-only Tensor64 source: `benchmarks/n64/kernels/head_argmax.c:t64_argmax_q6` (lines 5–16), `t64_kernels.h` Kernel 6, `e2e_decoder_v1/e2e_core.c` S_HEAD and Q6 epilogue at approximately lines 428–495. The issue's suggested `t64_kernels.c` does not exist; implementation is split into kernel files.
- CPU source: NEC *VR4300/VR4305/VR4310 User's Manual*, 7th edition, U10504EJ7V0UMJ1, Table 3-12, printed page 76, and pipeline discussion. Consulted local private extraction through `/Volumes/NVM/n64-research/n64-reference/emulators/cen64/private/rights-unclear/vr43xx.txt`, lines 2907–2920. No manual bytes copied into deliverables. Source notes: `n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md`. Cache geometry is also documented in the preliminary MIPS R4300 Revision 2.2 source notes, printed pages 21–25. Vendor-family documentation is not console timing calibration.
- Evidence classes: implementation/source count = SOURCE-DERIVED; tests/disassembly = MEASURED-HOST; cycles/ms = ANALYTIC, UNCALIBRATED. No quality/training or clean-data claim.
- Current cursor: implementation and tests complete; next consumer is G2-A / decoder ABI integration. Resolve additive penalty semantics and score-unit conversion before matching quality conclusions. Console timing belongs to a later authorized hardware slice.
- Commit: **none**. Project instruction SCO-677 prohibits commits in this local-only workspace; this issue explicitly prohibits canonical Tensor64 edits. Durable issue attachments/work products preserve the four requested files without violating either constraint. No source repo was modified.

Full command outcomes are in `VALIDATION.txt`. All requested files are uploaded to the issue; the workspace remains their requested local location.

