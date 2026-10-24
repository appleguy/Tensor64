# Turn 6: ROWS12 prime-count reconciliation and Q16 Engram preregistration handoff

**Date:** 2026-10-24 · **Class:** analysis/draft only · **Lane M (model training) with C (runtime/export) interface**  
**Scope:** source-read audit of `EngramV2`, the CDB3 long-run recipe, X5v6 ROWS12 runtime, and the October 24 Q16 head screen. No repository changes, GPU tasks, new training, compiled C, SC64 access, or private data read.

## Decision: stop treating nominal ROWS12 geometry as the trained geometry

The turn-5 checkpoint-export bridge got the SOL11 approved codec and missing trained-bank producer right, but **omitted a deterministic training/runtime hash incompatibility** that would make a byte-perfect codec exporter useless for the largest Engram:

- `experiments/t64_quality/engram_v2.py:121–126` computes **`self.rows=[next_prime(r) for r in rows]`** when instantiating every EngramV2; it creates parameter tables at these *effective* lengths and computes indices modulo those values in `engram_v2_indices`. `byte_report` also prime-rounds. Supplying round integers in a trainer config does **not** create round-sized tables.
- `docs/research_notes/2026-10-21_cdb3_long_run_spec_v1.md` freezes the CDB3 model from a backlog row whose **nominal** Engram spec is `rows=[1,179,648, 1,966,080]`, `heads=4`, `d_head=64`, INT4, 8K. The trained parameter shapes and hash moduli must therefore reflect **the next primes**, not the literal JSON row counts.
- `benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h`, when compiled with `X5V6_ENGRAM_ROWS12`, instead uses literal `X5R_ROWS_O2=1179648`, `X5R_ROWS_O3=1966080`, 15 entries per sector, as do `scripts/build_heldout_x5_v6.py` metadata and the current physical probe. That ROWS12 path is a **synthetic capacity/performance probe**, not a verified loader for the actual trained CDB3 table. It cannot accept the prime-rounded model merely by packing its FP32 rows into 34-byte entries: **its modulo divisors disagree for most hashed keys**, and some last trigram rows have no declared sector range.

### Exact effective geometry (source-derived, arithmetic independently checked on Mac CPU, NOT a model test)

| Quantity | Nominal CDB3/ROM ROWS12 | **Actual `EngramV2` effective prime table** | Difference |
|---|---:|---:|---:|
| Bigram rows per head | 1,179,648 | **1,179,649** | +1 |
| Trigram rows per head | 1,966,080 | **1,966,123** | +43 |
| Rows across four heads/order | 12,582,912 | **12,583,088** | +176 |
| FP32 trainable table coordinates, d_head=64 | 805,306,368 | **805,317,632** | +11,264 |
| Logical 34-byte INT4+scale payload | 427,819,008 B | **427,824,992 B** | +5,984 B |
| Bigram sectors/head, 15 rows/sector | 78,644 | **78,644** | 0 |
| Trigram sectors/head, 15 rows/sector | 131,072 | **131,075** | +3 |
| Total bank-only 512-byte sectors | 838,864 | **838,876** | +12 |
| Bank-only allocated bytes | 429,498,368 B | **429,504,512 B** | +6,144 B |
| First absolute LBA (bank start 8192) | 8192 | 8192 | 0 |
| Final absolute LBA | **847055** | **847067** | +12 |

These are **conditional on keeping the existing `EngramV2` next-prime semantics and the packed15 SD layout**. They do not prove the checkpoint actually finished or that a 12× physical layout already used model weights.

**Hash consequence is much worse than the few extra rows.** For a fixed 32-bit hash `H`, `H % 1179649` generally differs from `H % 1179648`; the same holds for the trigrams. Nearly all lookups after the first full modulus differ, so an image can pass row count, SHA, CRC and nibble parity yet retrieve **different learned rows**. Export success MUST include exact hash-modulus parity.

### Three mutually exclusive resolution choices

**P1: Retain trained prime geometry (recommended default).** Parameterize C/ROM constants to the checkpoint's actual eight table shapes; use modulo 1,179,649 and 1,966,123, with base LBA 8192, per-sector=15, effective sectors/head [78,644, 131,075], total 838,876 and last LBA 847067; update address oracle, metadata and all expected sector counts. This is the only route that reuses a checkpoint trained under the existing `EngramV2` without rehashing its row assignments. **Not a free ROM patch:** exact hash, left-context, payload codec, transport and performance need independent tests.

**P2: Keep existing C composite ROWS12 geometry.** Change the training model to permit exact composite row counts, then retrain/rederive table contents **under those exact modulo constants**, with new source revision, manifest and QAT evaluation. The current `next_prime`-trained tables cannot be reindexed by simply truncating or padding 44 rows/head-equivalent because modulo changes lookup assignments across the whole table. Do not convert an old trained image in place.

**P3: Choose the approved SOL11 base geometry for a first deployment-quality experiment.** `rows=[98,317, 163,841]` are already primes and match the legacy C `X5V6_ENGRAM_ROWS12=0` constants. This avoids the prime-count problem but is a different model capacity and memory budget. Its **262,164 sectors = 134,227,968 B**, 8 heads, 34-B row payload with 128-B entry strides, first LBA 8192, last 270355. A future Q16-student must still resolve tokenizer hash/sentinel and external left context; it cannot reuse old 8K row weights as if the keys were unchanged.

**Explicit rejection:** change only the `engram_v2.rows` JSON to match old C integers and then claim parity. The trainer immediately prime-rounds them again. Likewise, do not merely mask `hash % nominal` after training or clip indices to a shorter SD bank.

## Corrections and gaps in turn 5

1. **Prime rounding was acknowledged but not applied to ROWS12.** The turn-5 draft specified both `prime-rounded rows` and the old fixed 838,864 sectors, without noting they conflict for the actual CDB3. Amend every ROWS12 cost and producer contract to distinguish nominal/C-ROM from actual/trained.
2. **The owner-approved SOL11 codec is an 8K reference, not automatic authorization for Q16.** Its signed 4-bit high-first offset coding and Q15-first K/V fusion remain a good design starting point. Q16 must separately freeze a new runtime profile; no recombination of old `T64ENG02` low-nibble/two's-complement reader, X5 synthetic sanitizer and SOL11 trained encoder is allowed.
3. **One 8K physical-probe source is not yet a trained-bank decoder.** `sol11_row_contract.py` is a reference row *packer* and hashing oracle. `scripts/build_heldout_x5_v6.py::engram_real_assets` synthesizes matrices/norms; it does not populate eight trained `engram.tables.*` from a checkpoint. The generic `e2e_decoder_v1/export_e2e_v1.py` includes checkpoint-derived projector output for a restricted geometry but omits SD rows and quantizes before Q15 scale storage. Turn 5's narrow bridge remains necessary, now gated on effective row dimensions.
4. **Tokenization status advanced while the old draft called it unresolved.** `docs/research_notes/2026-10-24_q16_compact_trunk_manifest_v1.md` reports the Qwen-derived **16,384** tokenizer SHA `69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a`, EOS=0, a Q16 train export (219,260 documents; 900,002,942 original UTF-8 bytes), disjointness against exact hashes, and a pinned scorer. These are **repo-reported, not independently rehashed here**. However the 16K head-screen manuscript is **DRAFT-COMPLETE, NOT FROZEN** until the paired 8K anchor is integrated and its first real trained score passes. Thus there is no reason to invent a new Q16 tokenizer for an Engram trial, but there is equally no approved Engram-on Q16 checkpoint to export.
5. **The Q16 head-screen is explicitly dense, no Engram/no MoE.** `2026-10-24_q16_compact_trunk_manifest_v1.md` describes `d_model=512`, 5 physical layers, 1 loop, 1536 shared FFN, 16K tied or rank-128 head, and `use_engram=False`, `engram_v2=None`. Its CE head-screen and its eight-K control **cannot** be interpreted as E1's Engram-on CE/KD comparison. The next Engram quality experiment must be specified as a separate extension **after** the Q16 head/scorer choice, with a fresh matched Engram-on CE control and teacher target contract. Do not borrow CDB3's 8K NLL or mix the different heldout instruments.
6. **Potential trained-table optimizer cost was understated.** At effective CDB3 ROWS12 size, fp32 tables alone are `805,317,632 * 4 = 3,221,270,528` bytes (~3.00 GiB). A naive fp32 AdamW accounting of parameter + gradient + two moment buffers is `12,885,082,112` B (~12.00 GiB) for just the table, excluding activations, resident trunk/head, kernels, other optimizers, fragmentation and checkpoint copies. These are **upper-bound/simple-accounting planning values for dense-state AdamW**, not observed GPU usage and not necessarily valid for memory-optimized sparse table updates. The nominal 427.8 MB INT4 *deployment* payload is not a training VRAM estimate.

## Next preregistration gate: G0, effective rows and tokenizer/header contract

This is cheaper and logically prior to the full checkpoint export. It can be drafted from public source and evaluated on synthetic fixtures by the owning lead later. No user data or GPU is needed for the **spec**, and no repo changes are made here.

### G0 input manifest, fail closed

For each considered deployment arm, require the following fields **explicitly sourced**:

| Name | Meaning | Required validation |
|---|---|---|
| `checkpoint_arch_config_sha`, `source_commit`, `checkpoint_sha256` | Model instance that learned the rows | Check actual loaded tensor names/shapes against the manifest; reject if no EngramV2 or wrong `use_engram` flag |
| `tokenizer_sha256`, `vocab_cardinality`, `sentinel_id`, `eos_id`, `normalizer` | Student token-ID universe and document reset semantics | Verify `sentinel_id == vocab_cardinality` in EngramV2, codepoints/bytes and special IDs explicitly; uint16 transport permits 16384 |
| `hash_seed`, `hash_multipliers_sha`, `orders`, `heads`, `d_head` | Learned token address function | Assert exact hash multipliers, arithmetic 32-bit wrapping, table/head order, C 16-bit token read order |
| `requested_rows_per_order`, `effective_rows_per_order` | Nominal architecture vs truly instantiated tensor sizes | **Require equality to `next_prime(requested_rows)`** for current EngramV2; explicit C compiled constants equal effective sizes |
| `rows_per_sector`, `entry_stride`, `payload_bytes`, `sector_lba_origin` | Storage profile | Compute per-table ceil(row/rows_per_sector) separately and assert row slots fit in 512B; all table start LBAs/checkpoints fixed |
| `left_ctx_policy`, `eos_reset_policy` | Prefix keys at document/window boundaries | Compare `[sentinel,sentinel,t0]`, `[sentinel,t0,t1]`, nonempty history `[p2,p1,t0]`; no implicit C sentinel at i=0 if training expects external history |
| `row_quantizer`, `proj_quantizer`, `fused_kv_layout` | Train→export numeric semantics | Offset-binary high-even + BE-FP16 floor/requant and Q15-first 8×64 GEMV tiles; separate source digests |
| `bank_only_image`, `image_origin_lba`, `source_data_sha` | Prevent writing the wrong area or wrong bytes | Offline payload starts at logical LBA 8192, not 0; no card write without the authorized hardware owner |

A profile has an **effective-size fingerprint**, not merely a requested-config fingerprint. Old 8K, new Q16, base-slot128 and ROWS12-packed15 are **separate fingerprints**.

### G0 test vectors and exact expected failure signatures

**G0a: effective-shape sanity**. An *offline synthetic* instance with `rows=[1179648,1966080]` must report `effective_rows=[1179649,1966123]` and tensor shapes `[(1179649,64)]*4 + [(1966123,64)]*4`. Do not instantiate the full model just to check this; the source's pure `next_prime` helper is sufficient. A future trained checkpoint inspector must read the tensor headers **without allocating a second full model**, then crosscheck all eight shapes.

**G0b: hash/disagreement tripwires.** On token tuples `[0,1]`, `[8191,0]`, `[8192,3]`, `[16383,16382]`, `[16384,1]` (the last sentinel only when Q16 and as context, not a regular vocabulary token), compare the **raw 32-bit mixed hash** and the reduced row ID using every head under both old composite and trained prime divisors. Classify “raw hash equal but reduced row index differs” separately from a true arithmetic/endianness mismatch. Fail if a fixture intended for trained CDB3 uses old composite divisors. Also test 8K sentinel 8192 vs Q16 sentinel 16384 and two preceding token IDs across a sample-window boundary.

**G0c: sector-boundary and last-row coverage.** Enumerate first/middle/last rows of all eight trained tables and every table transition, including the extra **43 trigram rows/head**. Check first LBA=8192, last LBA=847067, `per_sector=15`, `entry_stride=34`, valid payload offsets `entry*34`, never reading past sector bytes 509, and the 2-byte final slack; all remaining slots in the final partially filled sector are zeros. The nominal physical ROWS12 reader expects last LBA=847055 and fails this gate as written.

**G0d: 8K base control.** Repeat with effective rows `[98317,163841]` and the older 4-per-sector 128-byte strides; assert 262,164 sectors and last LBA=270355. Unlike ROWS12, base hash moduli are unchanged by `next_prime`. This distinguishes a widespread hashing error from a Q16-specific sentinel error.

**G0e: codec vs learned model output.** Once checkpoint access and an approved export task exist, align `engram.tables.*` with the adopted profile, emit trained rows with the stored-FP16-scale requantizer, produce fused K/V via the SOL11 Q15-first path, and score the same token stream/hidden-state in a host oracle. Check CRC and q code parity, intermediate Q6, final state, full-model logits and heldout BPB **separately**; physical N64 time/overlap may be checked only later under its lock. No quality, latency, or GPU result is claimed here.

**Gate decision:** **PASS** only when every selected runtime's hash modulus exactly matches the checkpoint's effective tensor rows, the manifest resolves tokenizer/sentinel/history, the row codec/export numerics agree with the target decoder, and C/ROM consumer parity is demonstrated. **FAIL** on any mismatch; never silently repack/rehash a previously trained table. **NOT-APPLICABLE** for Q16 dense head-screen arms without Engram; do not block those CE-only runs on this new Engram export gate.

## Research sequencing: back to the original teacher question

The source evidence does **not** make a teacher with Engram or MoE special or necessary. It establishes that any teacher-targeted Engram table study must be separated into:

1. **Student-vocab/Q16 head-quality choice**, using the already-scoped dense CE-only Q16 screen. This chooses the model/head and scorer; do not introduce an Engram-sized confound into its primary result.
2. **Engram E0 + G0 readiness**, on the chosen student tokenizer/architecture. Teacher-free task gradients must reach table rows after zero-value-projector warmup; hash/moduli/export must preserve those learned rows on the N64 target. MoE experiments separately require top-1 task-gradient correction or a declared router auxiliary objective.
3. **Same-architecture paired KD-versus-CE pilot**, **Engram-on in both arms**, same init, same original-byte exposure, exact train/heldout disjointness, same effective row sizes and tokenizer SHA, with valid teacher-byte-conditioned soft targets and identical *per-position* KD mask. Record target eligibility, excluded-special mass and missing support separately from top-K tail. Use a common hardware/software stack per comparison, never GPU-class mix.
4. **Mechanism attribution only after a real win.** If KD improves heldout BPB and survives deployment quantization, then compare teacher-conditioned n-gram priors vs counts-only vs random init under equal preprocessing/auxiliary FLOPs. Otherwise, Engram-specific teacher aggregation is lower priority than better general next-token distillation. Even strong CE-vs-KD improvement is not, alone, proof that hashed n-gram memory was responsible.

**Pre-registered evaluation constraints:** The October 24 Q16 compact manifest uses a draft paired-seed head screen (not yet frozen) and exact-once scorer over fixed UTF-8 bytes. A separate Engram/KD experiment must preregister a new *architecture*, matched CE/KD seeds (propose 1996/1997 plus a held-out expansion seed 1998 if power demands, not retroactively), source-document-blocked uncertainty and practical BPB improvement; do not copy its earlier `−0.010 BPB` or `−0.005 interaction` planning thresholds as measured noise floors. The 10B CDB3 model is an 8K, 837.3M-parameter training program, not the compact Q16 23.47M dense arm. Avoid attributing loss differences across data, head, objective and geometry to the teacher.

## Evidence and explicit limits

**Direct source reads:** `engram_v2.py::EngramV2.__init__/engram_v2_indices/byte_report`; `x5v6_engram_real.h` ROWS12 constants and hash/LBA functions; `test_engram_v3_c_parity_v1.py` (base parity self-check already understands prime rounding); `2026-10-21_cdb3_long_run_spec_v1.md` (CDB3 config, status and history); `2026-10-24_q16_compact_trunk_manifest_v1.md` (Q16 dense stage and tokenizer); `manual_sol_20261020/sol11/sol11_contract_v1.md` (approved historic 8K codec). **Arithmetic:** one stdlib Python CPU calculation of next primes and sector counts, no repo imports or tests. **Hypothesis:** future Q16 Engram KD gains, pretrained-row usefulness and eventual N64 runtime cost. **Absent:** any checkpoint tensor inspection, live GPUs, completed Q16 head screen, row export, compiled-C parity, physical ROM execution, or valid cross-tokenizer soft labels.

**Follow-up owners and minimal instruction:** t64-training must first compare **actual checkpoint tensor dimensions** against target runtime constants and should freeze the Q16 CE head screen separately. t64-codesign should choose *prime-correct C ROWS12* or *new exact-composite training*, never “just pack a trained checkpoint” against old modulo constants; it owns C consumer hash/sector parity. wrx-lead should not produce an expensive teacher cache until the Q16 head and valid projection contract are chosen. No repository edit, commit, model read, inference, GPU admission or hardware action is authorized by this draft.

**STATUS: CONTINUE**: a source-verified row-count mismatch and several independent execution/freeze gates still require resolution.
