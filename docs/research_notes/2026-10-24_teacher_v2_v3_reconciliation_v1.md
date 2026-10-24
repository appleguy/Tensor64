# Teacher selection: v2 -> v3 reconciliation (t64-training, 2026-10-24 ~13:3x PDT)
Authority: owner adoption of v3 (words verbatim in ledger 587363e5; report e8651bf1). Adoption of the METHOD is not an unpause: KD experiments, the 35B cache and the Nemotron smoke stay paused until the owner's words or normal queue admission.

## What is superseded (historical evidence only, do not cite as a gate or control)
| Item | Status |
|---|---|
| Qwen3.5-9B-Base as default teacher/control | Removed by the owner. 9B is an optional small-teacher contestant with no special status. |
| B2-50-Q9B rows (KD helps, seeds 1996/2001, mean -0.0474 vs 9B-teacher CE pair, ledger c934641b/ab06f032) | Kept as a measured historical result (50 M tokens, 8K CDB3 student, replay windows). Not the v3 control. |
| B2-50-Q35B pre-registration (ledger 11:0x): KD-35B arms with CE arms REUSED from the 9B pair | Superseded: control is a fresh CE-only student. Not run. |
| 481 tok/s and top-32 mass >= 0.90 hard gates | Replaced by measured quality-vs-total-GPU-hour Pareto; k chosen by student ablation. |
| 35B cache (WRX, stopped after chunk 003), 9B cache (assembled, 6.1 GB) | Historical artifacts for the old 8K 9B-student setup; a v3 cache is content-addressed per teacher/tokenizer/conditioning and is NOT built from these. |
| v2 windows (1,848; overlap-filtered 1,529; Wikipedia 0 after filter) | Kept as REPLICATION panel only, never v3 confirmation (t64-data winscan: web-edu 157/600, books 77/300 overlap with G2). |

## v3 chain: owner, status, dependency
| # | v3 step | Owner | Status |
|---|---|---|---|
| 1 | Candidate manifest (hf_id, full revision_sha, created_at, license, tokenizer/config sha, quant artifact sha) for the 5 + optional | t64-training (Luna metadata fetch, free, no weights) | dispatched 13:3x |
| 2 | Eval manifests: Stage A 512 independent docs, Stage B >= 2,500 docs (>= 500 per 5 target domains: conversation 40 %, narrative 20 %, everyday facts 15 %, short instruction 15 %, continuity 10 %), source rights, disjointness vs student train + locked eval | t64-data builds, t64-training freezes hashes | NOT started; needs t64-data source inventory for the five domains (missing domain is reported, not faked); no post-cutoff slice exists yet |
| 3 | Resident-route receipts (measured peak, no offload, >= 1.5 GiB reserve, 8K/16K, logits path, per-position top-k + write rate) | wrx-lead, GPU admission | 0 of 5 qualify today (partial: 35B Q4_K_M 21.15 GB ~1.5 GB spare; Gemma file labeled INSTRUCT; Nemotron Q4_K_M did not fit; LFM2.5, OLMo unmeasured) |
| 4 | Tokenizer-compat axis (8K primary, Qwen-mix 16K secondary) + byte-span projection test vectors, "token-string projection, not marginalisation" label | t64-codesign (CPU) | in progress (tokenizer_compat_v3.py) |
| 5 | Stage A/B scoring | wrx-lead GPU | BLOCKED: steps 1-3 + owner unpause / queue admission |
| 6 | Student: fresh CE-only Tensor64 student, same init all arms, 3 paired seeds pilot | t64-training | student = winner of Q16 CE head screen (stage 1) or frozen 8K; Q16 export build running |
| 7 | Paired-seed CE-vs-KD (equal-step and equal-GPU-hour families), then N64 measurement | t64-training + hardware lane | PAUSED by owner (11:55) |

## Checkpoint provenance to settle before any scoring
Gemma-4-26B-A4B: v3 says the unsuffixed repo is BASE and `-it` is instruct; wrx-lead's measured file label was INSTRUCT: resolve the GGUF's source repo + sha before attributing 0.6696 bpb. Nemotron: local snapshot 434456c9 must be confirmed as the 3.5-Lightning-30B-A3B-Base revision.
