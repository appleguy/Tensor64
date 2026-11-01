# First actual 16K CE-versus-partial-KD quality gate: independent paired replay

**2026-11-01, 11:45 a.m. PST.** Original SCO-339 selection run, read independently for the instruction-teacher Mission `f40a7b19-c5de-42db-b44f-091e60b48e08`. This is a **HOST / UNCLEAN Stage A selection-only** comparison. It is not Stage B, a production quality claim, or a training permission.

## Exact inputs and independent replication

The already-running owner-authorized supervised GPU1 run `E:\Tensor64\sco339_eval_20261101\GPU1_STAGEA_V1_20261101_01` produced two distinct successful, source- and checkpoint-hashed, per-document readbacks. No evaluator process was restarted or duplicated.

| Pinned input | SHA256 | BPB on same 499 documents |
|---|---|---:|
| `CE_BPB.json` | `33183092e10d276f52a66f6c4f569e68b26333e5edc81cf3fa5318b32e778896` | 1.5512024046079145 |
| `KD_BPB.json` | `44cfa012cefe14509ea275698d244308dfaa64a4c185f0ff4e4f6304e5923598` | 1.550449018270341 |

Both source files match exact **499 ordered document SHA keys**, **2,588,362 UTF-8 bytes**, **655,762 targets**, per-document token/byte counts, and the Stage A selection manifest `fd57fbbaea35d61a927b71a006fa70e1cf302e16fab23455d1f461f6f24d0881`. Checkpoint identities come from the original supervisor's `RUN_STATUS.json` and the two source files, not filename inference. Private input copies remain under `/Volumes/NVM/Tensor64-Private/teacher-eval-20261101-sco339/` and are not committed.

An independent CPU-only replay reconstructs each arm from its document NLL, checks both input SHA256s, strict aligned doc/byte/token identity and manifest/tokenizer/policy, then draws **10,000 paired document-bootstrap samples** (seed `20261101`). Source: `paired_student_selection_delta_v1.py`; three negative/positive fixture tests in `tests/test_paired_student_selection_delta_v1.py`, all pass. No GPU, model, teacher, console, cloud, Stage B or lockbox accessed for replay.

| Decision quantity | Verified value |
|---|---:|
| KD minus CE, bits per byte | **-0.000753386338** |
| Paired 95% bootstrap percentile interval | **[-0.001920452412, +0.000414909978]** |
| Bootstrap draws with KD BPB lower than CE | 89.94% |
| Bootstrap draws meeting the fixed **-0.005 BPB** teacher gate | **0 / 10,000** |
| Predeclared SCO-339 gate | **Not met** |

**New 11:50 a.m. PST interim 8K reference:** the same original SCO-339 one-shot subsequently completed the CDB3-MoE-3B **8K** Stage A BPB stage at **1.27010795327408** over the same 499 document identities and 2,588,362 bytes (different 8K tokenizer SHA `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`; original checkpoint SHA `5855afc10d727a616fadc18485b389666ac29bb51ff8e1eb8e622c4c587aff83`). Best 16K KD BPB is **22.07% higher**. This triggers the **>5% gap investigation**, but the comparison is **not matched-training-budget evidence**: original 8K checkpoint step **22,888** vs 16K step **1,526** (~15× steps), with different tokenizer and target counts (8K 711,953 vs 16K 655,762). It is not scientifically valid to attribute the gap to the 16K tokenizer alone or to discard it without a matched position-budget comparison. The one-shot 20-prompt text stage was still running at this checkpoint; never interrupt it.

The original 16K KD checkpoint received teacher-target dose for only approximately its first 382 updates, so this finding applies to the **existing partial-KD arm**, not a properly optimized future post-trained LFM or Nemotron KD experiment. The interval includes zero and does not justify claiming a meaningful improvement. Bootstrap fractions are resampling frequencies, not posterior probabilities or causal p-values. Both report individual bootstrap intervals, but the paired interval above is the appropriate comparison because source documents match one-to-one.

**Exact immutable replay receipt:** private `PAIRED_SELECTION_DELTA_v1.json` SHA256 `2b01391ccf01cbe3a2dbb5b2bbbfc598cd329bb06c47472477e2becc6435a4f9`. Its small aggregate-only copy is tracked in `SCO339_PAIRED_SELECTION_DELTA_20261101.json`.

## Interpretation with real official post-trained teacher evidence

The concurrent official post-trained LiquidAI/LFM2.5-8B-A1B precision study *did* produce 660 full 128,000-way teacher distributions per Q4/Q6/Q8/BF16 source, with **606/639 eligible ordinary byte targets**, and 26/26 official HF/GGUF token-ID parity. Mean KL(BF16||Q4) = 0.1048815 nats, Q6 = 0.0273531, Q8 = 0.0139697. Q8 is a more faithful scoring precision; this does **not** establish that KD helps the student, or that the C1 score-only source is globally disjoint and ready for training. Original complete report: `LFM_POSTTRAINED_FULL_PRECISION_GPU_COMPARISON_20261101.md`; original manifest `wrx_gpu1_cofit_v10/FULL_PRECISION_LADDER_Q4_Q8_BF16_001_MANIFEST.json`.

The separate BF16 GPU2 256-token native completion probe (8 source-visible prompts, 2 native EOT, mean 236.5 emitted tokens) exited zero and released its exact GPU2 lease at **2026-11-01 11:38:55 PST**; this is termination behavior, not factual quality. No additional launch occurred in this replay. A 20-prompt BF16 quality prototype exited 1 on `BatchEncoding.ndim` misuse; leave the immutable failed run intact and do not repeat the same deterministic error. A V2 worker source was observed as staged, not claimed as run.

## Live allocation and next action

At the 11:40–11:45 a.m. PST readback: GPU0 physical RTX4090 was occupied by DeepSeek V4.1 Maya (~22.6 GiB); its canonical lease's historical `free` text must **not** be mistaken for release. GPU1 physical RTX4090 carried the **SCO-339** selection one-shot parent and canonical lease `SCO-339-CE-KD-STAGEA-GPU1-20261101`; CE and KD finished successfully while the **8K BPB** stage was underway. The planned SCO-301 Q4 V10 root `gpu1_lfm_posttrained_c1_run_20261101_02` was **not** invoked: GPU1 is already owned. GPU2 RTX3090 had 0 MiB and a canonical `free` row after verified BF16 run release; this is available capacity, not runtime ownership. Native 24-hour System log still contained historical nvlddmkm event 153 record `1292984`; no time-based override is authorized. Any future GPU2 scoring or Nemotron trial requires fresh event, process, UUID, 400W, RAM, queue and exact CAS lease admission. No Qwen reload, stop, model switch or session interruption.

1. Let the existing SCO-339 parent finish its **8K BPB, two-arm 20-prompt text and rubric**, and release GPU1. Read the final receipt. Do not duplicate or preempt it. Compare 16K to 8K and the actual text; the student-quality floor controls the next allocation.
2. Given the **observed failure of the -0.005 BPB gate**, do **not** treat the existing partial-KD checkpoint as proof to bulk-generate teacher shards or start a new student KD run. Preserve the post-trained LFM/Q8 source-scoped 606 eligible byte-target rows as a research asset. Match post-trained Nemotron vs LFM teacher behavior and measured student quality only after the quality and source-disjointness gates.
3. Resolve the global held-out/source-family leakage residuals (178 train/4 val HMAC hits, 297 train/2 selection lexical exclusions, all-turn and semantic audits); **no C1 student-training promotion** in the interim. SCO-301 original owner, SCO-295 original source-shard owner, SCO-309 curriculum owner, and downstream SCO-302/SCO-339 are unchanged.
4. If a new GPU1 teacher job is authorized after SCO-339 completion, **reconfirm exact v10 source/policy/receipt plus live conditions** and do not reuse the pre-existing Q4 plan after its **2026-11-01T21:30:00Z** expiration. Continue only in original issues and native Mission, no new tickets or paid services.

**Retention:** input source files/aggregate receipt private under Tensor64-Private, preserve at least to 2026-11-30. Tracked aggregate JSON, replay code, fixtures and this summary in the one canonical Tensor64 main checkout. No raw private scored text or 499-document per-item scores in Git.
