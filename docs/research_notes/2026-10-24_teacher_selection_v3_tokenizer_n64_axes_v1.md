# Teacher-selection v3: tokenizer-compatibility and N64-gate axes (t64-codesign, 2026-10-24 ~1:2x PM PDT)

Owner instruction (1:00 PM PDT, A51): adopt teacher-selection v3 (`2026-10-24_teacher_selection_v3_fresh_eval_report.md`, e8651bf1); keep tokenizer compatibility separate from public capability, predictive likelihood, GPU performance and student-level transfer. Owner follow-up (~1:1x PM): "If you find any reasons like missing tokenizer to disqualify some candidates, that is fine."
This note is the codesign side only. It ranks nothing: the axes below stay separate and the v3 Pareto vector is not collapsed. CPU only, no weights, no model call, no download, no GPU, no WRX access.

## 1. Tokenizer-compatibility axis (MEASURED-CPU)

**Label: token-string projection and byte-aligned boundary agreement, NOT marginalisation over teacher token sequences.** All "mass" below is empirical occurrence mass on gold text (share of teacher token occurrences, or of text bytes). It is not model probability mass: projectable/excluded/tail probability mass needs teacher logits and is MISSING until a resident scoring route exists (v3 sec. 12: 0 of 5 candidates have one, t64-training 13:09).

Inputs: 1,920 frozen train excerpts (`common_train.jsonl`, 1,925,493 bytes; the same set as the 10-23 boundary-coverage result), 0 teacher round-trip failures. Students: frozen 8K (`experiments/t64_quality/tokenizer.json`, sha 1e2fcb26...) and Qwen-mix 16K (`t64_qwen_mix_16384.tokenizer.json`, sha 69582074...). Tool: `experiments/teacher_transfer_v1/tokenizer_compat_v3.py` (21 s). Result JSON: Private `.../teacher_landscape_20261023/tokenizer_compat_v3_20261024/result.json` (sha 94287f08...). 95% intervals are document-level bootstrap (2,000 draws, seed 1996).

Columns: *boundary coverage* = share of student token ends that are also teacher token ends (a student position whose next-token distribution can be read from one teacher position); *teacher kept* = share of teacher token ends that are also student ends; *exact occ* = share of teacher token occurrences whose byte string is exactly one student vocabulary entry; *excluded occ* = 1 - exact occ; *exact bytes* = share of text bytes covered by those exact tokens; *vocab exact* = student vocabulary strings that are exact teacher entries.

| Teacher | Student | Boundary coverage [95% CI] | Teacher kept | Exact occ | Excluded occ | Exact bytes | Vocab exact | Teacher tok / student tok |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B-Base | frozen 8K | 81.59% [81.38-81.81] | 96.72% | 83.32% | 16.68% | 75.36% | 7804/8192 | 0.844 |
| Qwen3.5-35B-A3B-Base | Qwen-mix 16K | 90.77% [90.55-90.98] | 99.92% | 92.21% | 7.79% | 89.12% | 16383/16384 | 0.908 |
| Nemotron-3.5-Lightning-30B-A3B-Base | frozen 8K | 81.24% [81.03-81.46] | 96.60% | 82.34% | 17.66% | 75.79% | 7749/8192 | 0.841 |
| Nemotron-3.5-Lightning-30B-A3B-Base | Qwen-mix 16K | 89.53% [89.30-89.75] | 98.86% | 90.99% | 9.01% | 89.10% | 15432/16384 | 0.906 |
| Gemma-4-26B-A4B | frozen 8K | 80.59% [80.36-80.84] | 97.02% | 83.21% | 16.79% | 73.72% | 7844/8192 | 0.831 |
| Gemma-4-26B-A4B | Qwen-mix 16K | 88.11% [87.87-88.35] | 98.49% | 90.49% | 9.51% | 85.86% | 15729/16384 | 0.895 |
| OLMo-Hybrid-7B: **PROXY only** (OLMo-3-1025-7B tokenizer; OLMo-Hybrid's own tokenizer not verified) | frozen 8K | 80.38% [80.18-80.58] | 97.84% | 81.09% | 18.91% | 74.68% | 7799/8192 | 0.822 |
| (same proxy) | Qwen-mix 16K | 88.37% [88.16-88.58] | 99.89% | 89.67% | 10.33% | 88.20% | 16341/16384 | 0.885 |

Checks: the Qwen rows reproduce the independently recorded 81.6% (8K) and 90.8% (16K) from the 10-23 plan and boundary-coverage runs; a tokenizer measured against itself gives 1.0000 on every ratio (null check).

### Reading it (what it does and does not say)
- **Student vocabulary matters more than teacher choice.** Going 8K to 16K adds 7.5-9.2 points of boundary coverage for every teacher; the spread across the three priority teachers is 1.0 point at 8K and 2.7 points at 16K.
- **The 16K student is Qwen-derived, so its row favours Qwen by construction** (16,383 of 16,384 entries are exact Qwen strings; the gap to Nemotron/Gemma at 16K is partly that, not an intrinsic Qwen advantage). If a non-Qwen teacher wins on likelihood or transfer, the student tokenizer should be rebuilt with the teacher-parametric builder (`pruned_qwen_tokenizer.py`) and this table re-measured. At the frozen 8K, which was not built from any of these teachers, the three are within 1.0 point of each other.
- At 8K all three leave 16.7-17.7% of teacher token occurrences without an exact student token (and 24-26% of text bytes); at 16K that falls to 7.8-9.5% (11-14% of bytes). These are the occurrences where a P1 byte-to-first-student-token projection is a lossy approximation.
- Teacher-kept 96.6-99.9% means almost every teacher boundary has a student twin; the loss is on the student side (student tokens that straddle teacher boundaries), which is where a soft-label cache needs a labelled approximation.
- Differences between teachers are statistically clear on this excerpt set (intervals about +-0.2 points) but small in absolute terms. This axis alone does not separate the three teachers and is not a ranking.

### Candidate status on this axis (owner: tokenizer-type disqualification is acceptable)
| Candidate | Status |
|---|---|
| Qwen3.5-35B-A3B-Base | MEASURED. Frozen P1 map 3e895319 applies (byte-level). |
| Nemotron-3.5-Lightning-30B-A3B-Base | MEASURED. Local tokenizer = HF snapshot `434456c9a6753f29d24e23c95d622aaf17111b3b` (refs/main on the Mac; tokenizer sha 623c3456..., identical to the sha used for the 10-24 P1 map e088b324). wrx-lead 13:10 reports the WRX copy at the same revision; its tokenizer hash was not compared (no WRX access). The P1 map carries an UNREVIEWED EOS-pair choice (`</s>`(2) -> `<|endoftext|>`(0)). Hub config files read 10-24 ~7 PM (rev 434456c9, small JSON only, no weights): `config.json` and `generation_config.json` give eos_token_id 2 (`</s>`), bos 1, pad 0, while `tokenizer_config.json` and `special_tokens_map.json` give eos_token and pad_token `<|im_end|>` (id 11), add_bos/add_eos false, no chat template. The checkpoint's own files disagree, so which marker separated documents in pretraining is UNKNOWN (found by the independent review, finding on EOS evidence); the 2->0 choice matches the model config, not the tokenizer config. |
| Gemma-4-26B-A4B | MEASURED with a SentencePiece (byte-fallback) tokenizer, round-trip clean. **A separate Gemma P1 producer now exists**: `teacher_sp_p1_map.py`, with pinned synthetic fixtures. This is a first-token projection, NOT marginalisation; the token-row map is not a Gemma inference/cache-admission receipt and partial UTF-8 byte pieces are excluded. Checkpoint stage (base vs instruct) still unverified per wrx-lead 13:10: its dir `gemma-4-26B-A4B` is rev 24548b62..., no "-it" marker read. |
| LFM2.5-8B-A1B-Base | **MISSING: no tokenizer file on the Mac (nothing under Private, tmp or the HF cache). Not evaluable on this axis; disqualified from the tokenizer axis unless the owner wants a tokenizer-only fetch** (not done: no download). Also not on WRX (wrx-lead 13:10). |
| OLMo-Hybrid-7B | **PROXY only**: row above uses OLMo-3-1025-7B's tokenizer as a stand-in; it is not a measurement of OLMo-Hybrid-7B. Weights not on WRX either. Treat as not evaluated. |

Re-run when v3 freezes: t64-training freezes the candidate and eval manifests; the same command on the frozen v3 stage-A/B documents takes seconds, so the table above is a pre-freeze reading on train-style text, not on the v3 evaluation sets.

## 2. N64-gate axis (teacher-independent; physical gate not yet runnable)

The N64 gate attaches to a **student checkpoint**, not to a teacher (v3 sec. 10 "N64 relevance", sec. 12 last row). A teacher can fail it only through the student it produces: answer length, ROM/RDRAM size, or latency regressions. So there is nothing to measure per teacher before a student exists. What is already known per **student tokenizer size**, from `2026-10-20_vocab_cost_n64_v1.md` (stage times MEASURED-PHYS on the 8K decoder; other sizes ANALYTIC/SIM, scaling confirmed linear in rows by the 10-23 head probe, GEMV x1.4991 / x1.9982 for 1.5x / 2x rows):

| Student head | Vocab | Head GEMV + logits loop vs 8K | Head INT4 + scales | RDRAM note |
|---|---|---|---|---|
| tied full-rank d=512 | 8K | baseline 34.4 ms + 2.5-3.8 ms | 2.11 MB | shipping size |
| tied full-rank d=512 | 16K | +37.6 ms/token | 4.23 MB | +2,113,536 B, 223 KB over the measured RDRAM headroom: does not fit as is |
| low-rank r=128 (head_a 128x512, head_b Vx128) | 16K | +11.8 ms/token | 1.09 MB | fits; model quality of rank 128 is the open Q16 head trial (A9 separate input first) |

N64 pass conditions for any finalist student (v3 sec. 10/12, not measured yet): final ROM size and cartridge packaging, RDRAM/KV peak, actual generated text on the console, warm and cold tok/s distribution, per-turn latency and correctness regressions, under the SC64 lock and the strict verifier, with physical, SIM and host results kept apart. Fast PI (19.46 MB/s) is not yet a production default (`2026-10-24_fast_pi_production_gap_v1.md`). 16K bytes/token gain is about +10% on validation, so tok/s targets must be read per byte when vocabularies differ.

## 3. Supersession record (v3 replaces these v2 rules; v2 stays as frozen history)
| Superseded | By | Effect on my rows |
|---|---|---|
| Qwen3.5-9B-Base as default teacher/control (`2023-10-23_kd_row_b2_50_q9b_prereg_draft_v1.md` row) | New matched CE-only Tensor64 student as the causal baseline; teacher chosen adversarially | The 9B pre-registration draft is history, not the baseline of any new row. Nothing deleted. |
| 481 scored tok/s hard exclusion | Measured end-to-end quality-vs-GPU-hour Pareto; 481 remains a planning reference | wrx-lead measured 1,320 tok/s end-to-end for the 35B Q4_K_M cache write (13:10); the other two have no cache-write rate yet. |
| Top-32 mass >= 0.90 hard exclusion | Coverage at k=16/32/64/128 + projected support + tail, k chosen by student ablation | No candidate is excluded on top-32 mass. |
| A47 Nemotron smoke | stays paused (owner distillation-experiment pause) | Map and bodies (0832bbca) are retained inputs; smoke rerun waits for a t64-training "resume". |
Owner pause scope: CE-only stages 0-1 may run; KD stage 2 and the Nemotron smoke stay paused (selector 12:46).

## 4. Reproduce
`python3 experiments/teacher_transfer_v1/tokenizer_compat_v3.py --texts <jsonl with "text"> --out result.json --student LABEL=PATH ... --teacher LABEL=PATH[=PROXY note] ...` (Python because the HF `tokenizers` library is the work; aggregates only, excerpts stay in Private). Teacher paths: Private `.../teacher_landscape_20261023/downloads/{qwen3.5-35B-A3B-Base,nemotron-3.5-lightning-30B-A3B-Base,gemma-4-26B-A4B}/tokenizer.json`; OLMo proxy: `AI_Agent_Runtime/tmp/t64-codesign/tokx/tk/allenai_Olmo-3-1025-7B/tokenizer.json`.

## Part 2 (2:23 PM PDT 10-24): d01 sweep tokenizers added; LFM disqualification reversed (t64-codesign)

Owner OK for tokenizer-only fetch (selector, "Yes, tokenizer files only"; no weights). Source: ChatGPT d01 (zd 20261024-132159-702d, `model_sweep_v1.md`, turns 2-6), whose file claims I re-read against the Hub API (metadata only) before fetching. Fetched `tokenizer.json` from the public Hub at pinned revisions into `AI_Agent_Runtime/tmp/t64-codesign/tokx/tk/pinned_20261024/` (scratch, README there). Hashes: LFM2.5-8B-A1B-Base rev 6cfb83b0 and LFM2.5-24B-A2B-Base rev 9156f24f: both sha256 `c4687c00...` (17,905,589 B, equal to the Hub LFS hash and to each other); Ling-3.0-tiny-base rev bab7297f `69b270ec...` (12,205,755 B, equals Hub LFS hash); OLMo-Hybrid-7B rev 4f1cc566 `73fd5254...` (7,137,177 B). Same tool, same 1,920 excerpts, same two students as Part 1 (13 s). Result JSON (aggregates only): Private `teacher_landscape_20261023/tokenizer_compat_v3_20261024/result_new_teachers_d01.json` (sha 400eb709...).

| Teacher | Student | Boundary coverage [95% CI] | Teacher kept | Exact occ | Excluded occ | Exact bytes | Vocab exact | Teacher tok / student tok |
|---|---|---|---|---|---|---|---|---|
| LFM2.5-8B-A1B-Base = LFM2.5-24B-A2B-Base (same tokenizer.json) | frozen 8K | 81.44% [81.23-81.65] | 97.94% | 81.86% | 18.14% | 75.94% | 7894/8192 | 0.832 |
| LFM2.5-8B-A1B-Base = LFM2.5-24B-A2B-Base (same tokenizer.json) | Qwen-mix 16K | 88.55% [88.31-88.78] | 98.89% | 90.14% | 9.86% | 89.18% | 15600/16384 | 0.895 |
| Ling-3.0-tiny-base | frozen 8K | 81.4% [81.2-81.62] | 97.08% | 83.16% | 16.84% | 74.79% | 7857/8192 | 0.839 |
| Ling-3.0-tiny-base | Qwen-mix 16K | 89.79% [89.58-90] | 99.44% | 91.6% | 8.4% | 88.02% | 15974/16384 | 0.903 |
| OLMo-Hybrid-7B | frozen 8K | 80.38% [80.18-80.58] | 97.84% | 81.09% | 18.91% | 74.68% | 7799/8192 | 0.822 |
| OLMo-Hybrid-7B | Qwen-mix 16K | 88.37% [88.16-88.58] | 99.89% | 89.67% | 10.33% | 88.2% | 16341/16384 | 0.885 |

Label: MEASURED-CPU token-string projection and boundary agreement, same caveats as Part 1 (not marginalisation, not probability mass).

### What changed from Part 1
- **LFM2.5-8B-A1B-Base is no longer disqualified on the tokenizer axis.** The Part 1 "MISSING" line meant "not in the local caches", not "not published": the Hub model repo carries `tokenizer.json`. Its boundary coverage (81.44% at 8K, 88.55% at 16K) is within 1.2 points of the three priority teachers at 8K and between Nemotron and Gemma at 16K. LFM2.5-24B-A2B-Base shares the byte-identical tokenizer, so the pair isolates checkpoint, not tokenizer (ChatGPT's turn-2 idea; matched-tokenizer study is a hypothesis for t64-training, not a finding). ChatGPT's own measurement of the same numbers (81.44/88.55, 97.94, 81.86) is reproduced exactly.
- **OLMo-Hybrid-7B is not a proxy row any more.** The OLMo-3-1025-7B proxy file and the published OLMo-Hybrid-7B `tokenizer.json` have the same sha256 (`73fd5254...`), so the Part 1 numbers were already the real tokenizer's. Weights/runtime are still unmeasured.
- **Ling-3.0-tiny-base** (new candidate from d01) has the best 16K coverage of the new rows (89.79%) but is not above Qwen-mix 16K's own-teacher number (90.77%, Qwen-derived by construction).
- Local Qwen3.5-35B, Nemotron and Gemma tokenizer files equal the Hub's current Base-repo hashes (Qwen fe000e3e..., Nemotron 623c3456..., Gemma 12bac982...). ChatGPT's observation that Gemma Base and -it tokenizer.json differ does not touch the Gemma row: the file measured is the Base one.

### Reproduce (Part 2)
`python3 experiments/teacher_transfer_v1/tokenizer_compat_v3.py --texts <Private common_train.jsonl> --out result.json --student frozen8K=experiments/t64_quality/tokenizer.json --student qwenmix16K=<Private tokenizer_design_v1/t64_qwen_mix_16384.tokenizer.json> --teacher "LFM2.5-8B-A1B-Base=<pinned lfm25.tokenizer.json>" --teacher "Ling-3.0-tiny-base=<...>" --teacher "OLMo-Hybrid-7B=<...>"`
