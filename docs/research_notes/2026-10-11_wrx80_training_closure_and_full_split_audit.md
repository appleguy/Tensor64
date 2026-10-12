# Tensor64 / Ultra: cross-host WRX80 completion and independent split audit

Date: October 11, 2026. Main only; Mac Pro and WRX80 audited directly. This increment follows training audit commit 5d86cec and rights/split hardening commits d8e4c37 and 9b26326.

## 1. Completed WRX80 50k run, verified

Native Windows run directory: `T:\z-scratch\t64q1\runs\t64cs_ablate_noengram_50k_nr_20261011`.

Completed **50,000/50,000 steps** at 17:40:15 PDT with 409,600,000 training tokens, cumulative **54,695 training tokens/sec**. The final model's checkpoint is 342,687,972 bytes; SHA-256 `67a168ee96c2be831988fdae8264c1a946c7aabac226d30083522eea71842beb`. Full optimizer `latest.pt` was 1,028,075,450 bytes SHA-256 `0eef51f4f5430937c2a4c98762f784f49551162450300631ae5f4f4216819285`. Final `progress.jsonl` SHA-256 `591b1623c31f0c56f50c1e3d4c92dc90c510da7bef6fc9dbaf18afc4c08a9075`, final persona eval SHA-256 `acff10b89b19cac350ce5c737c3c61c64a87e31b27ae8cb449094d45eee41ee1`.

Final validation: FineWeb NLL **3.6631**, TinyStories NLL **1.6911**, instruction NLL **2.7657**. Existing persona rubric: overall **40.7**, seen **47.8**, held-out **34.5**. These are historical checkpoints from older synthetic persona material, not results for the new unapproved Ultra-embodied 100-example shard. **TinyStories validation is contaminated** as independently quantified below.

At 19:59 PDT, WRX80 had **no running T64-CS training process**, GPU 0% instantaneous utilization, and 10,420 MiB VRAM in use by other systems/services. Do not assume the GPU is available for a new job without a new reservation/resource gate. No inference service, tape writer or other job was changed.

## 2. Matched-run forensic audit: prior comparison is NOT causally interpretable

WRX80 already has `pilot10k_p0_hybrid_nr` (unshared KV) and `pilot10k_p3_kvshare_nr` (shared KV), both completed at 10,000 steps, 81.92M tokens, common architecture dimensions and nominal seed 1996. Historical validation:

| Metric | KV unshared (P0) | KV shared (P3) |
|---|---:|---:|
| Cumulative train tok/s | 51,784 | 52,748 |
| FineWeb NLL | 3.8183 | 3.8662 |
| TinyStories NLL | 1.829 | 1.8497 |
| Instruction NLL | 2.6623 | 2.7171 |
| Held-out persona | 31.3 | 35.4 |

**Their `train_persona.bin` SHA-256 differ** despite same declared 1996 seed: P0 `1c0fc64b779af08c379431282fbdf092861deb6444bef23d16f88cb2d0d4d8bc`, P3 `9ea8c6b63eb9cd4ac1167399df904575a2fa03586203876f3433bcbc37375b39`. Therefore these differences cannot prove which architecture is superior. Same issue for the WRX80 50k Engram-on vs Engram-off comparison, where persona binaries also differ. The original persona generator applies random paraphrase variations *before* it seeds the global sampler; its seed does not freeze the generated data.

`training_material/sample_retro_persona_v2.py` provides an **opt-in** local RNG seeded before all variation and pair sampling. It does not modify the legacy generator, replace older corpus files, or admit source text for training. Its first 256 records' content-independent field-framed SHA-256 fingerprint at seed 1996 is `4213a47fde587f9b06b152cb2403115178e5b884363da6f2eb95750a20865285`.

`experiments/t64_quality/audit_training_pair_equivalence.py` strictly requires equal train/validation and tokenizer SHA-256 inputs, equal persona corpus SHA-256, equal training parameters, and exactly one expected architectural difference. The source evidence and two blocked comparisons are in:
- `docs/research_notes/2026-10-11_wrx80_four_run_hash_verified_snapshot.json`
- `docs/research_notes/2026-10-11_wrx80_training_pair_comparability_audit.json`

Mac Pro and WRX80 **six training and validation binary hashes plus tokenizer JSON all match exactly** as observed by read-only Windows SHA-256 and pinned Mac queue. It is the separately generated persona corpus that differs between historical trials. New Mac A1/A2 queue already pins exact persona bytes and correctly avoids regenerating that file.

## 3. Full exact-document validation overlap, all EOS-delimited documents

New read-only `experiments/t64_quality/audit_eos_document_overlap.py` uses original SHA-256 pins, read-only uint16 memmaps, EOS token ID 0, BLAKE2b indexed 128-bit hashes and exact equality verification. Only record indices, token counts and offsets are stored, **never tokenized text**.

| Family | Validation documents checked | Whole-document duplicates | Matched validation tokens |
|---|---:|---:|---:|
| TinyStories | 1,000 | **50 (5.0%)** | **9,309 (4.576%)** |
| Alpaca-cleaned instruction | 6,513 (nontrivial EOS docs) | **1** | **150 (0.012%)** |
| FineWeb-Edu | 1,000 | **0** | 0 |

TinyStories duplicates are **one contiguous 50-story block**, validation document indices **289–338**, training document indices **169,116–169,165**. These exact whole-document matches span 9,309 tokens, consistent with the earlier 9,311-token contiguous sample extension containing document-boundary context. The single instruction match is validation document index 6474 and train document index 5552. This does NOT prove the underlying Hugging Face official splits overlap, since original source record/revision metadata is missing.

Important: Zero FineWeb whole-document matches is **not proof of clean split**. The scan does not measure shared snippets, near duplicates, duplicates crossing EOS boundaries, source record lineage, copyright or PII.

Versioned read-only outputs:
- `docs/research_notes/2026-10-11_tinystories_full_eos_document_overlap_v1.json`
- `docs/research_notes/2026-10-11_instruct_full_eos_document_overlap_v1.json`
- `docs/research_notes/2026-10-11_fineweb_full_eos_document_overlap_v1.json`

No original training/validation binaries were modified. Historical metrics remain historical; it is not correct to claim uncontaminated generalization from existing TinyStories scores.

## 4. Train launch remains blocked

`docs/research_notes/2026-10-11_matched_kv_rights_gate_v1.json` declares `launch_authorized=false`. The four underlying source families lack complete record-level acquisition revisions, chain-of-title/attribution review, PII/takedown signoff, independent reviewer approval and owner training authorization. The TinyStories split collision makes this a material blocker even if administrative source-rights checks were completed. The Alpaca-cleaned dataset license metadata and narrative conflict (CC BY-4.0 versus CC BY-NC 4.0) also requires attention.

The A1/A2 Mac Pro 10k queue remains **prepared but not running**, and the existing checkpoints, inference processes, LTO tape and N64 are unmodified. The new Ultra 100-example shard remains unapproved for training; held-out 120/40 tests are frozen.

## 5. Highest-value next increments

1. Trace the **50 contiguous duplicate TinyStories records** back to a pinned upstream revision and raw document IDs. Determine whether the cause is duplicated upstream stories, cached local processing or train/validation construction. Do not assume cause from binary-only evidence.
2. Prepare an independent versioned held-out dataset only from sources with verified rights and original document provenance. Avoid simply deleting overlaps and calling the rest independent.
3. Resolve the specific CC BY-4.0 / CC BY-NC 4.0 Alpaca-cleaned discrepancy, original content rights, and attribution/PII ledger; have an identifiable independent reviewer and explicit owner admission before new data are used.
4. Use v2 deterministic retro generator only in separately versioned, reviewed future corpora. Never silently regenerate historical `train_persona.bin` or mix in unapproved Ultra candidates.
5. Once gates pass and host is safely available, run matched A1/A2 Mac Pro canaries and 10k trials sequentially with **identical data byte hashes and independent heldout**; then judge quality versus memory, not tok/s alone.
6. WRX80 performance profiling should be read-only or isolated from agent inference. Preserve the full 50k MoE checkpoint and collect independent generation samples after provenance/eval corrections.
7. Do not choose E girl-gamer, F game-review host, or G hacker personality arms until controlled blind experiments are requested. Ultra remains the N64 herself and balanced Style B is the default.

Continue this bounded workstream on the next one-word **Next**. No background task or training process is claimed launched by this checkpoint.
