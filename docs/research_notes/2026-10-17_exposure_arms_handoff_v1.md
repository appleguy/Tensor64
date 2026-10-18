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

## Results (2026-10-17)

- **Item 3 — stopped as directed.** `experiments/t64_quality/tokenizer.json` has 8,192 BPE vocabulary entries using every ID from 0 through 8,191. IDs 0 and 1 are already `<|endoftext|>` and `<|pad|>`; the highest IDs are ordinary BPE pieces. There is no unused ID for `<|fact|>`. The least-invasive path that preserves the frozen tokenizer is to keep the family marker in sampler/document metadata, but that does not provide a learned in-vocabulary token. Adding one requires a tokenizer/model vocabulary change, so no token prefix was implemented. L249b is marked `blocked_no_free_vocab_id`.
- **Item 4 — static specs created; queue not appended.** `queue_long_v2_append_wave23_exposure.json` has the three requested arms and factual, IFEval, and sampled companions. L249a uses L246 as its matched control because L240 has no factual-family tokens: the only changed setting is `fact_exposure_mult=3`, with target shares general 48.286%, simplewiki 3.714%, facts 48.000% at the same 1B-token budget. L249b is the blocked fact-token placeholder with dependent companions. L249c changes only the schedule versus L240: WSD with a 10% linear cooldown. At 7630 × 131,072 = 1,000,079,360 tokens and 180k tok/s, each runnable training arm is estimated at 1.54 RTX 4090 GPU-hours; evaluation time is excluded. The factual arms use L246 rather than L240 so each remains a single-variable comparison.
- **Item 5 — eval-only diagnostics wired.** `--engram-mute` bypasses the branch after strict checkpoint loading; `--head-fp16` uses an FP16 output-head copy while retaining the fake-quant input embedding and other QAT paths. Both default off and do not change checkpoint state. The queue accepts these flags for factual and decoding eval rows and gives each variant a distinct output directory. `queue_long_v2_append_wave23_diagnostics.json` defines D1 factual + IFEval and D2 factual + IFEval rows on `L98b_s3_c96_207_on_L231`. L98b is selected as the current target: held-out assistant NLL is 2.164 versus L98a's 2.259; its IFEval result is within noise of L96f/L98a.
- **D3 — 0 prompts exceed 96 tokens; 0 exceed 128 tokens under hard lower bounds.** I counted mandatory repeated prompt text with the frozen byte-level BPE vocabulary/merges and used the minimum one-token answer after a required repeat. The longest mandatory repeat is 73 tokens, plus one token for the requested answer. The fixture's `number_words` constraints are upper bounds; the remaining checkers impose no longer fixed output floor. This is a hard-feasibility count, not a prediction that typical answers fit a 96-token SFT cut.
- **Validation:** `py_compile`, JSON parsing, `git diff --check`, and the focused CPU suite passed (24 tests: queue append, WSD schedule, and fact exposure). PyTorch is unavailable in this Mac Python environment, so model-forward behavior was not exercised here. No GPU evaluation was run and no jobs were appended, as required by the handoff.
- **Commits:** items 1–2 are in `be78f2e` and `4c7c16c`; items 3–5 implementation/specs are in `368d487`; this results addendum follows that implementation commit. All commits use the requested co-author trailer.
