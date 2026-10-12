# Tensor64 / Ultra: native G3 streamed-group PI measurement, model Pareto and collision-aware Engram

**Date:** 2026-10-12. **Owner-authorized private testing only.** Work on **main**; preserve active inference, N64/Tape production, source binaries, checkpoints, other agents, and the separate untracked Nintendo Power archive.

## Milestone: real physical N64 G3 grouped-streamed PI

Implemented `benchmarks/n64/grouped_stream_probe.{c,h}`, isolated target `MODEL_GROUPED_STREAM_PROBE=1` in `bench.c`/Makefile, and unique, fail-closed, *build-only* `scripts/build_grouped_stream_physical.sh`. The benchmark's geometry is bound by a unit test to the **trained WRX80 G3** configuration: **2 distinct groups × 2 layers per group × 3 recurrence passes**, width 512, FFN 2304, shared hot KV. Each core group is **4,227,072 packed bytes**; **8,454,144 bytes** staged total from a dedicated, synthetic, read-only 16 MiB SC64 ROM asset. The benchmark is **NOT a decoder**, executes **no attention, FFN, RSP or KV**, and cannot claim generated tokens/sec. No live weights or private raw corpus copied to ROM.

The native N64 `SC64A9NQ69` (firmware 2.20.2) used the project's guarded SC64 serial/USB supervisor. Console AUX responded to PING and allowed **warm relaunch, without physical power-cycle**. A read-only capture was taken after a host-quiet interval; no SRAM reads during the timed DMA benchmark. Both captures contain full 32KiB `T64HW02` envelopes with DONE state, valid CRC, unique ROM/build-ID association and explicit PASS events.

### Matched physical PI result

| Attribute | Default PI control | Optimized PI |
|---|---:|---:|
| Actual verified PI registers LAT/PWD/PGS/RLS | 64/18/7/3 | **5/7/15/1** |
| Matched generated 16 MiB weight asset SHA256 | `ca7719ccd3ffddd8cc2d7e88214b25c42696c8ad5959179d937f35f467a9fdfd` | **identical** |
| Unique ROM build-ID | `t64rom1:8cffeec8e38fc5355a056736` | `t64rom1:4547c94222d5d9d7006391fb` |
| ROM SHA256 | `977ef5a20d34a148ccde71d3aee532c2226ffbb1d8fa2f43b90962e8b50b02b8` | `129d83bfb4cce4c635fbfd0a08cc322853664fe8a2e143a72fc420823a3cbf01` |
| Transferred ROM→RDRAM | 8,454,144 B | 8,454,144 B |
| Physical PI ticks | 75,301,831 | See optimized strict report |
| **Physical PI transfer rate** | **5.262661 MB/s** | **11.977630 MB/s** |
| Measured speedup | 1.0× | **2.275965×** |

Both captures separately validated:
- A **4,227,072 B fully resident allocation** coexisting with two 131,072 B readback slabs inside actual 8 MiB RDRAM.
- Different source-group signatures, with identical signatures across PI timing profiles.
- Three local repeated passes over the same resident full-group data (no additional PI reads); checksum preservation.
- Independent source readback repeatability and total PI transaction/byte counters.
- Strict *local experiment-specific* parser. The existing generic extractor exited **2** because no supported `META,schema` was emitted for the new G3 experiment; we did **not** reinterpret its failure as a generic pass. The dedicated validator independently checks the envelope/DONE/CRC/build-ID and exact 2 group × 3 reuse events, and has synthetic corruption/failure tests.

Artifacts (all outside Git except numeric metadata):
- Baseline ROM/ELF/manifest/SRAM: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_8cffeec8e38f/`
- Optimized ROM/ELF/manifest/SRAM: `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/grouped_pi_g3_4547c94222d5/`
- Verifier: `scripts/verify_grouped_stream_physical.py`
- Reports: `docs/research_notes/2026-10-12_physical_grouped_g3_8cffeec_strict_acceptance_v2.json`, `2026-10-12_physical_grouped_g3_optimized_pi_strict_acceptance_v1.json`, and `2026-10-12_physical_g3_pi_optimized_vs_default_v1.json`.

**Interpretation:** G3's modeled **10,567,680 streamed bytes/token** imply a physical *bus-only* upper bound of **1.133421 tokens/sec** with measured optimized PI throughput. This is NOT actual native model generation speed: CPU/RSP compute, cache/scratch/high-water RDRAM, memory dependencies, SD access, and overlap remain unmeasured. The 5.26 MB/s result was a **default PI register profile issue**, not a hardware ceiling. New measurements replicate earlier ~11.98 MB/s physical PI performance with G3-sized staged transfers.

## Existing equal-budget long-run quality

WRX80 two matched **80,000-step / 655,360,000-token** new from-scratch studies finished and passed *both final/latest SHA256 checks and frozen persona/source/arch/step/QAT admission*: **G6** FFN2304 width512 3×2×2 NLL **3.7039**, **G4** width640 FFN1536 3×2×2 NLL **3.6876**. G3 2×2×3 FFN2304 80k prior result NLL **3.7599**. These are only **exploratory FineWeb scores**, not clean generalization or Ultra character intelligence. G4/G6 analytical N64 speeds ~0.81/0.79 tok/s are below target; G3 cost model ~1.10 but actual decoder still unmeasured. Therefore G4 has a lower loss at significant physical cost; G3 stays a hardware-aware reference.

The Mac A2 12k (98,304,000 training tokens) and E1 Engram-only 12k checkpoints were separately SHA verified. A2 FineWeb NLL **4.1539**, E1 **3.8975**. A direct intervention on **three independently SHA-pinned out-of-training-mixture Pan Docs hardware documents** found E1 Engram ON **4.389164 NLL**, OFF **4.277325**; off wins by **0.111839**, reinforcing earlier hybrid results. The Pan Docs family was not intentionally in training, but FineWeb raw web overlap has not been fully ruled out, so don't call gold disjoint. Mac M3 12k was still active at last check and must not be declared completed until its immutable receipt verifies.

## Collision-aware Engram prototype

New non-invasive `experiments/t64_quality/collision_aware_engram.py` builds exact-key-guarded hash tables with deterministic frequency admission. Unlike the current learned fixed-slot hash with aliased unrelated n-grams, wrong key→no hit→**zero retrieval**. It keeps a trainable residual scaling initialized **exactly zero**, with gradient to open only upon predictive benefit. Bigram/trigram keys pack into 64-bit slots, with a 14-bit/token code and reserved sentinel; read-only admission before training begins. Tests verify deterministic collision denial, hash compatibility with PyTorch reference, exact zero cold-start, and trainable gain.

**Prototype only**: *not* integrated into active trainer; no matched loss results, no SD-memory architecture verified. Exact 64-bit tags across two 524,287-slot tables cost roughly **8 MiB external memory** in addition to the embeddings; cannot be assumed resident in RDRAM. Before another long run: benchmark on-source key hit rate (frequency-weighted), causally test collision avoidance with a matched train-only canary, and profile real SC64 random retrieval latency. Avoid teaching the model from pinned heldout Pan Docs.

## Newly started speed-oriented training on WRX80

Since the original 80k G6/G4 queue finished, the WRX80 safely admitted and launched a new create-only, sequential 80k x 2 group:
- **G8** 2×2×3, 512-wide FFN1792, modeled PI **8.983 MB/token**, bus-only upper bound **1.333 tok/s**, cost-model ~1.194 tok/s, model-only RDRAM headroom ~2.81 MiB.
- **G9** 2×2×3, 512-wide FFN2048, modeled PI **9.775 MB/token**, bus-only upper bound **1.225 tok/s**, cost-model ~1.145 tok/s, headroom ~2.24 MiB.

Both are train-from-scratch 80,000-step / 655.36M-token studies using exactly the same frozen Windows data, persona, 1996 seed, QAT schedule, and training recipe as prior G1/G2/G3/G4/G6 80k controls. Queue and immutable receipts: `experiments/t64_quality/run_streamed_groups_windows_longnight_v3.py`; `T:\z-scratch\t64q1\runs\overnight_streamed_long_20261012_v3\events.jsonl`. The runner is configured to fail closed, preserve agent gateway/inference, check GPU resource admissions and never overwrite prior checkpoints. **No result exists until final receipt passes.**

## Next autonomous decisions

1. Verify Mac M3 terminal exit, checkpoint SHA/QAT/tokens, then run Pan Docs E1/A2/M3 at identical token cap and freeze the out-of-mixture result.
2. Check WRX80 G8/G9 final hashes and compare 80k FineWeb/instruct/persona on equal budgets to physical-PI-bounded tok/s and provisional decoder-RDRAM high water.
3. Native physical **compute+PI overlapped** grouped decoder trace using real RSP kernel, not just PI staging, to prove 1–1.5 generated tokens/sec and full 256-token KV memory fit.
4. Evaluate exact-key Engram lookup frequency/sample hit rate; train matched residual-aware ablation only after independent source-family evaluation is trustworthy.
5. Preserve raw tape, inference, software agents, all pre-existing checkpoints and untracked Nintendo Power corpus. Complete decoder quality and rights-approved release are still open.
