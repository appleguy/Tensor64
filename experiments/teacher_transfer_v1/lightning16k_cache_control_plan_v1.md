# Lightning 16K cache, CE control, and Tick queue plan

Updated: {{dt}}. Scope: O43 Lightning teacher/cache plan plus the O45 CE-control freeze-packet draft. This note does not freeze the corpus or architecture and starts no cache, training, scoring, or GPU work. WRX admission remains with wrx-lead.

## O45 freeze-packet draft

See `lightning16k_freeze_packet_draft_v1.md` for the concrete source-membership candidate, rank-128 MoE+Engram architecture JSON, 200M-token pilot budget, CE-only seed/config, hashes, and pre-freeze checks. It deliberately distinguishes the existing Q16 token-ID export from the Lightning-tokenizer training stream: the former uses tokenizer SHA `69582074…`, while the selected Lightning tokenizer is `1888c859…`. Do not launch against the old token IDs. The candidate needs a fresh Lightning-tokenized train/validation export and replay receipts before any freeze or WRX run.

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
4. WRX's admitted Lightning runtime must generate native-teacher logits for those requests and apply the pinned first-piece map by scatter-adding the full teacher softmax into 16K student IDs. **Proposed pilot record:** retain a validity bitmap over queried positions plus per-reason drop counts; store payloads only for valid rows, with uint16 student IDs, fp16 top-k log-probabilities, fp32 projectable mass `M`, fp32 conditional residual-tail mass, fixed `T=1` in the manifest, and replay/context sidecars plus hashes. Preserve `M` as per-row provenance; the current KD objective continues to consume the normalized P1 target and validity mask only. Do not weight the loss by `M` unless a separate objective is pre-registered. Evaluate k=32/64/128 under the existing top-k rule; no k is selected yet. In `meta.json`, place `projection_policy` and `projection_sha256` under `teacher` because the trainer checks those pins there. Pin teacher weights/quant SHA, tokenizer SHA, runtime/build SHA, projection/meta SHA, record SHA, route, dtype, mapped-mass quantiles, top-k mass, valid coverage, bytes, and elapsed time. Existing Q4_K_M SHA `3cada533ea50f9d3b65c884c201b98d561269b7a25103525b19c73701dde493a` is a candidate only; use whichever WRX quality/fit review selects and match that exact SHA for every cache run.
5. Before any real cache is consumed, integrate a reader/writer for the proposed record format and verify that decoding produces the expected KD tensors and loss on fixed fixtures. The current `kd_loss_v1.KDCache` reads dense `.npy` arrays and cannot read these records directly; the proposed layout is **not** a drop-in or currently implemented format. Verify serialized targets against a separately computed teacher NLL on sampled windows, test replay hashes, EOS/PAD handling, mask and mass closure, and retain per-record receipts. The current `kd_cache_v1.py` is not the Lightning production writer: it rebuilds a Qwen-style map and directly loads HF weights. WRX's implementation must accept the prebuilt map and admitted native runtime before any full cache job. Do not silently use HF BF16 or compare speeds across runtime routes.

### Codec decision (proposal; not implemented or admitted)

Adopt the separate valid-row record layout as the **target schema for the Lightning cache pilot**, because it preserves per-row projectable mass and avoids writing full payloads for invalid/unaligned rows. Keep the first empirical pilot at fp16 probabilities with the residual bucket and fp32 conditional tail/mass; do not adopt the optional log8/log4 encoding in that pilot. Keep k open until the real-row checks below pass. The first compression challenger is k64/log8, only after representative Lightning P1 rows establish its matched-gradient and held-out BPB fidelity; defer log4. `M` is recorded for audit/stratification, not silently applied as a loss multiplier.

The proposal and scratch patch are external review artifacts, not repository code: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-040717-7c38/artifacts/soft_label_codec_RESULT.md` (SHA-256 `62354d88e73a278cb99f84e58fc72685b7241711e1a296f4afde18c711dbc44e`) and `soft_label_codec_v1.patch` (SHA-256 `dbced3acb6f75a849a06474e580c597ea70782c4eb4342d2370ecd1321b3ed85`). Their reported sizes—k32/fp16 137 B, k64/fp16 265 B, k128/fp16 521 B, k64/log8 213 B per **valid** row—are analytic payload estimates, excluding bitmap amortization, context-ID sidecars, headers, checksums, transport, and compression. They are not directly comparable to the current dense `.npy` estimates below. The 50 passing tests and quality numbers belong to the isolated scratch candidate; no patch was applied here and no Lightning rows were measured. Integration still requires reader/writer parity, shard integrity, end-to-end I/O/disk checks, and the real-distribution quality criteria in `lightning16k_freeze_packet_draft_v1.md`.

The **existing dense `.npy` reader/writer reference** reserves `4k+3` bytes per attempted position (`topi` uint16, `topl` fp16, tail fp16, valid uint8): k=32/64/128 gives 131/259/515 B. At 3B positions this is 393/777/1,545 GB decimal per seed; at 650M, 85.15/168.35/334.75 GB; at the current 200,015,872-position pilot, 26.202/51.804/103.008 GB. These are capacity estimates, not measured output sizes, and invalid rows do not shrink the dense memmap. Do not compare these directly with valid-row codec payload sizes; estimate the codec's actual total only after measuring the valid fraction and adding bitmap, sidecar, header and receipt overhead. The pilot must measure projected tail fidelity and select the minimum qualifying k under the proposed criteria in `lightning16k_freeze_packet_draft_v1.md`; no k is frozen yet. `teacher_cache_packet.py` currently hardcodes a 40 GiB free-space floor in its candidate spec; do not use that unchanged for a full cache. Set the floor from the chosen budget plus headroom before packet generation and regenerate the packet checksums. Cache one set per seed because replay order and hashes are seed-specific.

The existing Python packet planner is retained because it must use Hugging Face `tokenizers` for exact byte-preserving replay and NumPy memory-mapped arrays for the trainer's `.npy` record contract. No new Python runtime code is introduced by this plan.

## CE-only control and trainer configuration

Use a fresh rank-128-head CE student as the baseline for its Lightning KD partners. Keep the already ledgered MoE + Engram choice fixed; do not reopen the A/C question. Use AdamW, not the N3B NorMuon arm, because the 3B ledger found NorMuon hurt the MoE arm. The dense 16K head is a separate quality-control architecture only. t64-codesign pre-registered the criterion that rank-128 loses less than 0.010 shared-byte BPB versus dense at equal tokens. Proposed seed pilot: `1996`, `1997`, `2027`; the first two retain the common recipe seeds, and the third gives the planned three-pair variance estimate. Three pairs estimate variance and declare no winner; the evaluation plan allows five, then up to eight pairs for confirmation.

The matched pair for each seed uses the same record, validation file, architecture design/normalized override, initialization seed, token budget, optimizer, and trainer source. CE control omits `--kd-cache`. KD changes only the frozen KD flags: `--kd-cache <that-seed-cache> --kd-semantics per-position --kd-lambda 0.5 --kd-lambda-schedule ramp-10-90-v1 --kd-require-projection-policy shared-specials-v1+eos-pair --kd-require-projection-sha256 c4400d846b23324cdbfe814af77fa44d677428b6497f811d23c400158a27572f`. The schedule uses the global optimizer step; its peak, total steps, and schedule ID are resume-pinned. Constant lambda remains available for legacy runs. Keep temperature 1.0; freeze all settings before opening paired results.

Trainer argv template (placeholders deliberately remain until the corpus and Tick architecture are pinned; dispatch it through WRX's argument-safe wrapper):

```powershell
$common = @(
  '--tokenizer','<rebuilt-16K-tokenizer-sha-1888c859...>',
  '--window-replay','<seed-specific-record-with-val.npz>',
  '--save-dir','<fresh-run-dir>','--steps','<frozen-token-budget/131072>',
  '--device','cuda:0',
  '--batch-size','32','--seq-len','256','--grad-accum','16',
  '--lr','0.002','--lr-schedule','wsd','--wsd-cooldown-frac','0.1','--min-lr-frac','0.1',
  '--warmup','100','--weight-decay','0.1','--optimizer','adamw',
  '--qat-start-frac','0.20','--qat-bits','4','--compile','model','--moe-dispatch','static',
  '--arch-file','experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json',
  '--seed','<1996|1997|2027>','--finite-guard','abort','--no-persona-eval',
  '--pause-file','E:\Tensor64\runs\PAUSE_ALL',
  '--ckpt-every-minutes','15','--latest-generations','2'
)
# Append only the paired arm's KD flags and its own fresh --save-dir.
# For P, include '--kd-cache','<that-seed-cache>','--kd-semantics','per-position',
# '--kd-lambda','0.5','--kd-lambda-schedule','ramp-10-90-v1' and the two projection pins above.
# Never pass --no-resume.
```

The architecture file is the full design JSON (SHA-256 `e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92`). The trainer asserts `vocab_size=16384` and `max_seq_len=512` against runtime values, removes them from the config kwargs, then records both the source-design SHA and canonical normalized-override SHA (`8a43c844d650e01d52db1fae9021c23bbf59eb8661379c1dab88aafa0629b038`). The matching readable override is `lightning16k_moe_engram_rank128_arch_runtime_override_v1.json`.

The 100-update warmup and 0.20 QAT onset are provisional common C/P settings from the QAT+KD review, not validated optima; at 1,526 updates, QAT starts at zero-based step 305 and runs for 1,221 updates. Keep the optimizer and moments continuous at the switch. The freeze packet records the pre-GPU requirement to pin one G3 BE-FP16 tile storage ABI, byte-exact reference bridge to the selected RSP Q0.15 arithmetic, and explicit zero/tiny-tile handling. Do not use this argv until those items are qualified and the trial is admitted.

For scale reference only, the prior 3B recipe used 22,888 optimizer steps × 131,072 = 2,999,975,936 tokens. The O45 draft instead proposes a 1,526-step / 200,015,872-token calibration slice sized to the currently pinned Q16 source selection; it is not a 3B quality verdict. Every run must have a fresh save directory and the same source pin; never pass `--no-resume`. Run the short pause/resume drill on the chosen elastic-depth arm before a long trial. None of these command placeholders are a launch authorization.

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
