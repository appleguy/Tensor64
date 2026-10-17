# Handoff: exposure / fact-token / WSD arms + zero-training diagnostics (Luna, 2026-10-17, owner-approved)

Context: `2026-10-17_dr_reports_synthesis_v1.md` (owner chose: replace sweep arms L243/L248 with these).
Trainer: `experiments/t64_quality/train_t64cs.py`; queue: `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py`
(per-job overrides via `TRAIN_KEYS`); sweep spec: `experiments/t64_quality/engram_v3_sweep_jobs_v1.json` (L240 = the
1x INT4 1B control to match). Rules: main in the canonical checkout, `scripts/check_upstream_main_only.sh` per unit,
stage only your files, small commits, CPU-only tests (no GPU, no WRX80 access; the coordinator appends jobs).
Other agents are editing benchmarks/, codesign/, and data receipts in this checkout - do not touch them.
Commit trailer: `Co-Authored-By: GPT-6-Luna (Codex) <noreply@openai.com>`.

1. **WSD schedule:** `--lr-schedule {cosine,wsd}` + `--wsd-cooldown-frac` (default 0.10; linear decay to the
   same final LR as cosine). Default stays cosine, so existing jobs are byte-identical. Unit test the LR curve.
   Allow `lr_schedule`/`wsd_cooldown_frac` in queue `TRAIN_KEYS`.
2. **Fact upsampling at fixed total tokens:** a sampler knob that raises the sampling weight of the factual/knowledge
   family (find how `refined_v3` / `knowledge` mixes are defined; L246 uses `refined_v3_knowledge`) so median fact-doc
   exposure roughly triples while total tokens stay fixed. Record the resulting family token shares.
3. **`<|fact|>` domain token:** prefix each factual/knowledge-family document with one reserved token. Find whether the
   8,192-token tokenizer has an unused/reserved id; if not, document the least-invasive option and STOP on this item
   (do not retrain the tokenizer). Must be off by default.
4. **Job spec** `experiments/t64_quality/queue_long_v2_append_wave23_exposure.json`: three 1B arms identical to L240
   except one variable each - L249a fact-upsample, L249b fact-token, L249c WSD-10% - each with `_factual`, `_ifeval`,
   `_eval_sampled` companions in the same shape as wave22 (`queue_long_v2_append_wave22_s3.json`).
5. **Diagnostics (eval-only flags + job rows L250d1/L250d2 on the best SFT checkpoint used by L96f/L98):**
   D1 `--engram-mute` (zero the Engram branch) for factual + ifeval evals; D2 evaluate with the output head kept at
   FP16 instead of fake-INT4. D3 (no GPU): count IFEval-lite-120 prompts whose minimum required output exceeds 96 student
   tokens and 128 tokens; write the counts into the results section here.
Finish: append a results section here (commits, tests, anything blocked), push, stop.
