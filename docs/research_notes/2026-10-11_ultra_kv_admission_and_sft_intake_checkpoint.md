# Tensor64 / Ultra: shared-KV admission and SFT intake checkpoint

Date: 2026-10-11. Training Coordinator increment 1. Main only; research/code tests and read-only static verification. **NO NEW GPU/MPS TRAINING, NO SFT ADMISSION, NO PHYSICAL N64, NO LTO CHANGES.**

## Verified state and provenance

- Reused the non-executing, matched 10,000-step A1/A2 queue introduced in main commit `5d86cec`: `docs/research_notes/2026-10-11_matched_kv_train_queue_v1.json`. Do not replace this queue or modify old checkpoints. A1 uses `kv_share_loops=false`, A2 `true`; all other model shape, optimizer, source mixture, QAT schedule and data sampling inputs are matched.
- The create-only admission verifier `experiments/t64_quality/audit_matched_kv_admission.py` hashed 14 input/holdout assets, compared against the queue pins and held-out locks, checked frozen source vocabulary 8192, isolated architecture and flags, verified absent new run dirs, and tested the *actual* `PreTrainedTokenizerFast` path used by the trainer. Report: `2026-10-11_matched_kv_prelaunch_admission_audit_v1.json`. **Static checks passed; train launch is not authorized.**
- The Mac Pro M2 Ultra hosts live GLM/DeepSeek Colibri and agent services; do not infer availability merely from free system RAM. The earlier two 50k Mac baselines each completed 409.6M tokens. See `2026-10-11_cross_host_training_throughput_and_kv_queue.md` for model-mismatched throughput comparisons.
- WRX80 T64-CS no-Engram MoE reference now completed **50,000/50,000** at `T:\\z-scratch\\t64q1\\runs\\t64cs_ablate_noengram_50k_nr_20261011`. Final snapshot: 409.6M tokens, cumulative 54,695 train tokens/s, held-out persona 34.5, FineWeb validation NLL 3.6631, TinyStories 1.6911, instruct 2.7657. SHA-256 of the existing `final.pt`: `67a168ee96c2be831988fdae8264c1a946c7aabac226d30083522eea71842beb`. This is a **different MoE topology** and cannot establish superiority versus A1/A2.
- Python: `/opt/anaconda3/bin/python3` has torch 2.3.1, transformers 4.50.3, tokenizers 0.21.1, numpy 1.26.4. Broad `AutoTokenizer` import encountered a broken SciPy dependency, but the trainer's **direct** `PreTrainedTokenizerFast` import, actual 8192-token tokenizer load and native torch CPU checks succeeded. Do not declare the intended trainer broken from the unrelated broad import route.

## CPU-only architecture and stream canaries

`experiments/t64_quality/test_shared_kv_training_canary.py` covers:
1. Identical initialization state tensors, with only KV-sharing policy differing.
2. Loop-zero K/V computed per physical layer, loops one and two reuse *that layer's* loop-zero K/V; A1 never reuses.
3. Causal masking: changing a future suffix does not change earlier logits in either arm, with or without INT4 fake-quant QAT.
4. Nonzero finite gradients backpropagate into the original K/V projections in both policies before and after QAT.
5. Independent samplers with identical source files, mix and RNG seed emit identical token batches and end RNG states. Dataset input to the two arms is independent of the KV policy.

These are deliberately tiny CPU tests with QAT-compatible dimension-64 geometry, **not** a full-width training run, inference benchmark, or proof of N64 runtime equivalence. The actual loops and on-console KV update semantics still require instrumented inference/hardware validation. The admission audit regression test mutates pinned input bytes, eval bytes and run occupancy in *temporary fixtures*; each mutation must block admission. No live dataset is modified.

## Hardware hypothesis, not a quality claim

For 4 physical layers × 3 passes, 2 KV heads, head width 64, and 256 tokens, current `footprint_report` estimates:
- A1 unshared INT8 KV = **786,432 bytes (768 KiB)**.
- A2 loop-shared INT8 KV = **262,144 bytes (256 KiB)**.
- Difference = **524,288 bytes (512 KiB), 66.7% less KV allocation**.
- Same current estimated 5,708,800 resident weight bytes; same estimated 2,113,536 streamed bytes/token (tied output head). The reported theoretical PI bus ceiling is not measured decoder speed and ignores compute/lifetime/prefill/retrieval.

A2 is attractive solely as a **memory-saving challenger**. The go/no-go depends on validation loss, factual/semantic utility, actual generation, and end-to-end hardware feasibility. Do not promote it because KV bytes fell.

## Training launch blockers and exact release procedure

1. **Source rights:** Pinning actual FineWeb-Edu, TinyStories, Alpaca-cleaned tokenized bins and retro synthetic persona input does not independently establish item-level chain of title, attribution, PII filtering, dataset revisions, or original acquisition records. Public dataset card license labels are necessary context, not sufficient clearance. Require signed independent source-rights/admissibility decision for this precise pinned snapshot. Do not admit magazine scans/OCR/movie dialogue or unapproved Ultra SFT.
2. **Resource:** Recheck real-time Mac/WRX process/GPU load and other agents' ownership before reserving training compute. Inference and other running jobs have priority. Never terminate or throttle them.
3. **Runtime and canary:** Recheck pinned inputs, frozen eval locks, exact trainer tokenizer path, and unit tests. Only after (1),(2) clear, create each previously absent target directory, copy *exact* original `train_persona.bin`, verify copied SHA-256, and run short bounded canaries sequentially. Record optimizer/memory, per-arm sampler traces, QAT transitions, finite gradients, loss, ability to checkpoint and resume, and generated answers. Never rely on sampler seeds alone without an identical actual data stream.
4. **Full 10k pair:** Proceed sequentially, preserve every prior run. Both 10k: 81,920,000 learning tokens/arm; batch 32, seq 256, seed 1996, 4×3, 512 hidden, 1408 shared FFN, 2 KV heads, QAT beginning at 75%, zero MoE/Engram. Freeze source and evaluation hashes. Compare at matched steps/checkpoints with paired NLL, deterministic prompts, actual examples and confidence intervals; do not mistake training tokens/sec for N64 inference tokens/sec.
5. **Expansion:** 50k studies only after meaningful held-out quality and physical-feasibility evidence. No winning-architecture declaration based solely on training loss or the current 33.x persona-score differences.

## Ultra SFT independent intake contract (not a training export)

- All **100** original Stage-00 dialogs and **190** assistant turns are still `candidate_not_approved`; existing desk research on 18 stratified records is **not human review**. Do not copy them into the trainer's current `train_persona.bin`: that bin is built by `training_material/synthesize_retro_persona.py`, independently of `persona/ultra/staging/ultra_female_sft_shard_00.jsonl`.
- Freeze 120 style and 40 embodied-console eval prompt sets by their respective SHA-256 locks. They are holdouts, **not** training records or human-certified answer gold. Check prompt/surface paraphrase contamination against all newly admitted data without disclosing eval contents to generators.
- Build a reviewer ledger keyed to source-shard SHA-256 and example ID. Record independent human reviewer, decision/reason, cited *claim-level* source with publisher/version/section and rights, factual correction, near-duplicate status, audience/age, embodiment accuracy (she **is the N64 hardware**), sober handling of serious issues, and consent-boundary behavior. Any missing evidence defaults to **REVIEW_REQUIRED**, never approved.
- Apply existing unchanged validators plus independent exact BPE token counts for each assistant message and complete turn; score short-first usefulness, expanded technical completeness, game help, factual truthfulness, instruction following, long-context continuity, safety and stylistic consistency. A short answer must not lose essential safety/technical meaning. Use response-length decode projections **only** at assumed 1.0/1.5/2.0 generated tok/s until independently measured.
- For adult banter require context-established adulthood; respect a stop request immediately. In minor-facing, unknown-age flirtation, or serious/medical/safety contexts, allow no romantic flirtation. Avoid mechanical keyword substitutions that weaken safety meaning.
- After genuinely approved data exist, create P0/P1/P2 from **the exact same frozen base checkpoint**, matched total examples/tokens/optimizer/rights/validation. P0 no new style-specific data; P1 balanced embodied Style B; P2 same meaning with compact-first answers. Evaluate semantic fidelity and actual response lengths. E/F/G gamer, host, hacker remain separate **unselected future controls**, never mixed in this initial trio.
- Neither first-pass source review, model judging nor assistant judgments can substitute for independent human approval. No training-promotable Ultra artifact is created here.

## Next `Next` increment

First revisit rights and source manifests, then check admission tests and GPU-process ownership. If rights remain blocked, produce a source-by-source evidence ledger and launcher-free matched canary instructions. If independently cleared and host isolated, run *only one* bounded canary first. Capture output hashes/status, and advance to second canary solely after validation.
