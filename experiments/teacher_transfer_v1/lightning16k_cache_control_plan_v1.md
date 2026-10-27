# Lightning 16K cache, CE control, and Tick queue plan

Updated: {{dt}}. Scope: owner O43, planning handoff from t64-training. This note does not freeze the corpus or architecture and starts no cache, training, scoring, or GPU work. WRX admission remains with wrx-lead.

## Projection map already built

Do not rebuild the map. t64-codesign reports this existing private artifact:

- Directory: `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lightning_p1_map_20261027/`
- Projection: `lightning_to_rebuilt16k.P1_projection.npy`, SHA-256 `c4400d846b23324cdbfe814af77fa44d677428b6497f811d23c400158a27572f`
- Metadata: `lightning_to_rebuilt16k.P1_meta.json`, SHA-256 `e8e34dceb81c18905dfd54103896fc52a280a3d955297d29f41dc046748dda49`
- Policy: `shared-specials-v1+eos-pair`; teacher tokenizer SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`; rebuilt-16K student tokenizer SHA-256 `1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db`.
- Structure: 130,073 of 131,072 teacher rows map to a student first piece; 999 added rows are excluded; teacher EOS 2 maps to student EOS 0; PAD 1 receives no mass; 16,382 student tokens are exact teacher tokens. This is a structural map. Real-text projected mass and aligned labelled-position coverage still need measurement.

## Cache plan

1. Freeze one exact 16K training-data manifest/mix and its tokenizer build before recording windows. The old 8K/Qwen records are incompatible. No matching Lightning 16K replay record was found in the prior inventory, so create none until the selected corpus, rights, and mix are pinned.
2. For each paired seed, use `train_t64cs.py --kd-record` in record-only mode to generate `x.npy`, `y.npy`, `y_len.npy`, `sha.npy`, optional `left.npy`, and `record_meta.json` from the frozen sampler. Generate one fixed `val.npz` with `--val-record` using the same pinned validation view and place its identical hash in each replay directory. These are separate invocations because each mode exits after writing its record. Run both record-only invocations with `--device cpu`; the record mode initializes the trainer/model but performs no forward/backward training step. The record contract is 32 × 256 micro-batches; it is single-process and disallows `--accum-ramp`.
3. Run `teacher_cache_packet.py` on each record with the rebuilt-16K tokenizer, Lightning tokenizer, teacher BOS 1, EOS 2, and the pinned projection plus metadata. It validates byte round-trip, re-tokenizes student windows into native Lightning IDs, produces requested teacher logit positions and alignment masks, and writes a candidate packet and checksums. Its `SPEC_CANDIDATE_NOT_ADMITTED.json` is only a request packet; it is not a cache receipt or GPU admission.
4. WRX's admitted Lightning runtime must generate native-teacher logits for those requests, apply the pinned first-piece map by scatter-adding the full teacher softmax into 16K student IDs, and write top-32 log-probabilities plus the explicit tail and valid mask. Preserve projected mass before renormalization in the receipt; below-floor or unaligned positions remain CE-only. Candidate output format is compatible with `kd_loss_v1.py`: `topi uint16`, `topl fp16`, `tail fp16`, `valid uint8`, replay `sha.npy`, and metadata. In `meta.json`, place `projection_policy` and `projection_sha256` under `teacher` because the trainer checks those pins there. Pin teacher weights/quant SHA, tokenizer SHA, runtime/build SHA, projection/meta SHA, record SHA, route, dtype, mapped-mass quantiles, top-32 mass, valid coverage, bytes, and elapsed time. Existing Q4_K_M SHA `3cada533ea50f9d3b65c884c201b98d561269b7a25103525b19c73701dde493a` is a candidate only; use whichever WRX quality/fit review selects and match that exact SHA for every cache run.
5. Verify cached targets against a separately computed teacher NLL on sampled windows, test the replay hashes, EOS/PAD handling and cache mask, and retain per-record receipt files. The current `kd_cache_v1.py` is not yet the Lightning production writer: it rebuilds a Qwen-style map and directly loads HF weights. Reuse its cache contract, but make the WRX executor accept this prebuilt map and the admitted native runtime before any full cache job. Do not silently use HF BF16 or compare speeds across runtime routes.

The cache arrays reserve 131 bytes per position (`topi` 64 + `topl` 64 + tail 2 + valid 1), before replay records and metadata. At the historical 3B-token budget this is about 393 GB per seed; at 650M it is about 85 GB. These are capacity estimates, not measured output sizes. `teacher_cache_packet.py` currently hardcodes a 40 GiB free-space floor in its candidate spec; do not use that unchanged for a full cache. Set the floor from the chosen budget plus headroom before packet generation and regenerate the packet checksums. Cache one set per seed because replay order and hashes are seed-specific.

The existing Python packet planner is retained because it must use Hugging Face `tokenizers` for exact byte-preserving replay and NumPy memory-mapped arrays for the trainer's `.npy` record contract. No new Python runtime code is introduced by this plan.

## CE-only control and trainer configuration

Use a fresh rank-128-head CE student as the baseline for its Lightning KD partners. Keep the already ledgered MoE + Engram choice fixed; do not reopen the A/C question. Use AdamW, not the N3B NorMuon arm, because the 3B ledger found NorMuon hurt the MoE arm. The dense 16K head is a separate quality-control architecture only. t64-codesign pre-registered the criterion that rank-128 loses less than 0.010 shared-byte BPB versus dense at equal tokens. Proposed seed pilot: `1996`, `1997`, `2027`; the first two retain the common recipe seeds, and the third gives the planned three-pair variance estimate. Three pairs estimate variance and declare no winner; the evaluation plan allows five, then up to eight pairs for confirmation.

The matched pair for each seed uses the same record, validation file, architecture JSON, initialization seed, token budget, optimizer, and trainer source. CE control omits `--kd-cache`. KD changes only the frozen KD flags: `--kd-cache <that-seed-cache> --kd-semantics per-position --kd-lambda <pre-registered value> --kd-require-projection-policy shared-specials-v1+eos-pair --kd-require-projection-sha256 c4400d846b23324cdbfe814af77fa44d677428b6497f811d23c400158a27572f`. Keep temperature 1.0; choose and freeze lambda and any schedule before opening paired results.

Trainer argv template (placeholders deliberately remain until the corpus and Tick architecture are pinned; dispatch it through WRX's argument-safe wrapper):

```powershell
$common = @(
  '--tokenizer','<rebuilt-16K-tokenizer-sha-1888c859...>',
  '--window-replay','<seed-specific-record-with-val.npz>',
  '--save-dir','<fresh-run-dir>','--steps','<frozen-token-budget/131072>',
  '--device','cuda:0',
  '--batch-size','32','--seq-len','256','--grad-accum','16',
  '--lr','0.002','--lr-schedule','wsd','--wsd-cooldown-frac','0.1','--min-lr-frac','0.1',
  '--warmup','1000','--weight-decay','0.1','--optimizer','adamw',
  '--qat-start-frac','0.85','--qat-bits','4','--compile','model','--moe-dispatch','static',
  '--arch','<pinned-MoE-Engram-architecture-json-with-head_rank-128>',
  '--seed','<1996|1997|2027>','--finite-guard','abort','--no-persona-eval',
  '--pause-file','E:\Tensor64\runs\PAUSE_ALL',
  '--ckpt-every-minutes','15','--latest-generations','2'
)
# Append only the paired arm's KD flags and its own fresh --save-dir.
# Never pass --no-resume.
```

For scale reference only, the prior 3B recipe used 22,888 optimizer steps × 131,072 = 2,999,975,936 tokens. Keep that budget only if the frozen 16K plan selects it. Every run must have a fresh save directory and the same source pin; never pass `--no-resume`. Run the short pause/resume drill on the chosen elastic-depth arm before a long trial. None of these command placeholders are a launch authorization.

## Tick ranking

Tick's item 1 is answered in `2026-10-27_lightning_teacher_match_plan_v1.md` section 6a: use rank-128 as the 16K student head; dense is a quality control only. Existing `vocab_whatif_v2` predicts 825–827 ms/token and 6.43 MB RDRAM for rank-128 versus 871–874 ms/token and 9.57 MB for dense, on a five-group FFN1344 fast-PI calibration. Label both `SIM, EXTRAPOLATED`: rank-128 is predicted to fit strict and stretch tiers, while dense is predicted to fail both. These predictions do not establish quality. The pre-registered quality check is equal-token BPB, with rank-128's loss below 0.010 BPB relative to dense.

1. **Student default:** rank-128 16K output head; hold the selected MoE + Engram trunk fixed.
2. **Width references:** 1024 and 1088 are already `MEASURED-PHYS` (710.911/737.328 ms/token; 7,377,888/7,527,648 B RDRAM high-water) on a 10-block fast-PI real-Engram shape; the 1344 control was 821.280 ms/token and 8,126,704 B. Do not transfer these values automatically to the MoE student. CPU-stage accounting remains unresolved, so do not infer a 4 KiB threshold.
3. **Next geometry axis:** t64-codesign owns the next one-factor depth/loop-reuse comparison. Keep the selected MoE + Engram recipe fixed and avoid a broad sweep.

The 1024/1088 Tick result says all three width means were inside their registered sensitivity bands, but CPU-stage sums did not reconcile with aggregate CPU-busy residuals. Keep that accounting gap visible; do not claim a 4 KiB cache threshold. The dense head comparison is retained for quality validation only; it is no longer a co-equal deployment candidate.

## Gates before execution

- Freeze the exact 16K corpus, train/validation membership and rights; create and checksum seed replay records; pin selected architecture, trainer commit, token budget, lambda, manifest, and shared-byte evaluation inputs.
- wrx-lead must admit the GPU and runtime route. Use one shared set of teacher/cache runs; no duplicate work.
- Preserve baseline-plus-delta Event 17 monitoring; stop on fatal/uncorrected WHEA or driver reset. This note authorizes no GPU, training, scoring, cloud, or hardware action.

## Source notes

- Teacher match method and O43 task ownership: `docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md`.
- Three-seed calibration and paired-control sequence: `docs/research_notes/2026-10-25_eval_strategy_v1.md`; pause/checkpoint flags: `docs/research_notes/2026-10-25_trial_pause_resume_plan_v1.md`.
- 1024/1088 PHYS and SIM-TICK comparison: `docs/research_notes/2026-10-26_tick_ffn1024_1088_console_result_v1.md`; 960/1152/1344 width anchors: `docs/research_notes/2026-10-25_tick_ffn960_console_result_v1.md` and `docs/research_notes/2026-10-25_tick_aprime_console_result_v1.md`.
- Existing MoE + Engram verdict and 3B scope: `docs/research_notes/ULTRA_DECISION_LEDGER.md`.
