# KD pre-registration DRAFT v3 (t64-codesign proposal for t64-training; started 10-25 PDT)

STATUS: DRAFT. Nothing here is frozen, nothing is run, no GPU, KD stage 2 and the Nemotron smoke stay paused until the owner lifts it. t64-training owns the freeze (manifest, seeds, statistics); wrx-lead owns admission; this draft only collects reviewed inputs. Supersedes for history only: `2026-10-23_kd_replacement_prereg_draft_v1.md` (frozen B2-50 row) and the 9B-Base row of the same day. Sources of every line are the disposition rows in `2026-10-25_chatgpt_queue_c_disposition_v1.md` (queue C; a ChatGPT result is a proposal until re-read, each row says what I re-read).

Token-budget thread (07) landed 02:49 AM PDT 10-25 and is folded into section 4 (rows T7-1..T7-9 of the disposition note).

## 1. Question and comparison structure
- Causal control: a fresh CE-only Tensor64 student on the same data, tokenizer, schedule and seeds (owner 10-24: Qwen3.5-9B-Base is no longer the default teacher or control).
- ONE confirmatory contrast, full alpha: KD (recipe below) minus CE-only, scored by the shared-byte BPB scorer. Power file `experiments/teacher_transfer_v1/paired_kd_power_SENSITIVITY.json` is for exactly one contrast: 3 paired seeds have zero power at 0.015-0.020 BPB, 5 seeds 0.19-0.55, 8 seeds 0.30-0.78 (2,500 documents, working noise; rows T5-4). Plan 5 seeds minimum, 8 if a prospective variance estimate allows.
- Descriptive arms (no alpha, reported with intervals, not claims): (a) constant lambda 0.45; (b) top-128 fidelity; (c) pruned teacher on the SAME logits and mask (rows T2-5); (d) in an exploratory second block only, teacher-generated continuations (rows T5-7), nothing generated before the pause lifts.
- Not in the first trial: chunk-alignment loss, byte-marginal training, instruction-tuned teacher substitution, any second contrast.

## 2. Loss and schedule (rows 1-9 of the KD loss thread)
- Per-position mask loss, as in the frozen B2-50 row: loss_i = (1 - lambda_t m_i) CE_i + lambda_t m_i KD_i over all labelled positions; m_i = 1 only where a byte-exact teacher target exists.
- KD term: forward KL on the top-64 projected teacher ids plus one tail bucket (T = 1); the tail log-mass computed by a stable logsumexp over ids outside the top-k (toy: bucket gradient equals the full forward KL exactly when the tail shape matches; `kd_toy_losses.py`, 4 tests). top-64 is a HYPOTHESIS until the teacher-mass diagnostic reports the top-64 mass on the chosen teacher (owner-gated GPU, at most one GPU-hour).
- lambda schedule: ramp 0 -> 0.50 over the first 10%, hold to 90%, ramp to 0 (integrated dose 0.45). AMENDMENT proposed from row 8: the constant arm uses lambda 0.45, not 0.50, so the pair isolates schedule shape at equal integrated dose.

## 3. Target construction (rows T2-1..T2-6)
- First-piece projection of the full teacher softmax onto the student vocabulary, scatter-added by first student piece, kept only at shared token boundaries (student end = teacher end), CE-only elsewhere. This is what `kd_cache_v1.py` already does.
- Shared-boundary rate (MEASURED-CPU, 1,920 excerpts): frozen 8K 80.6-81.6% across the three priority teachers, Qwen-mix 16K 88.1-90.8%; Qwen-mix 16K: 90.77% [90.55-90.98], teacher ends kept 99.92%. The old 8K replay plan masked 79.43%. Report both the queried and the valid-target counts.
- Cache-writer prerequisites (mailed to t64-training): a projectable-mass floor instead of the 1e-12 clamp (landed 57fec641, `t64_cache_hf` floor gap logged), mass-in-projection samples so lower percentiles are reportable, dropped rows counted by reason.

## 4. Coverage and cost (rows T5-2, T5-3)
- KD coverage = every labelled position of the student stream, not a 20% selection (the thread's 20% is a 5x smaller dose than this design; allowed only as a labelled dose arm).
- Teacher-hours at the lead-reported Qwen3.5-35B rate of 1,320/s (HOST-GPU, original receipt unaudited, unit written tok/s): 8.75 h and 5.45 GB for 41.6M positions, 10.52 h and 6.55 GB for 50M (ANALYTIC, `distill_data_cost_model.py`, 28 tests). Payload is the repo writer's 131 B per position at k = 32 (uint16 student ids, fp16 values, fp16 tail, uint8 valid; 67 B at k = 16, 259 B at k = 64); the 192 B figure applies only to a teacher-id format the writer does not use (corrected 10-25, row T7-1). Nemotron and Gemma cache rates, and every generation rate, are UNKNOWN: none is booked from prompt-processing figures.
- Token budget (thread 07, rows T7-1..T7-9; every interval is a HYPOTHESIS, no paper prescribes it): distinct teacher-covered positions are sized in stages: (0) no compute while the pause stands; (1) qualify one resident teacher on 1M scored-and-written targets end to end (row T5-8); (2) cap the first acquisition at 50M ATTEMPTED positions (about 39.71M usable if the old 8K plan's 79.43% alignment held, which is UNVERIFIED for the final teacher and tokenizer; 10.52 h at the Qwen rate if that rate is real); (3) 100M then 200M attempted only if paired student results show a gain per paid teacher hour (21.04 / 42.09 h, 13.1 / 26.2 GB). Hours follow attempted positions, so a target of N usable positions costs N / a attempts.
- Student exposures (90M student 4B-10B = 44-111 tokens per parameter; 200M student 8B-20B = 40-100) are planning ranges chosen by the thread, to be set from a held-out learning-curve slope; the primary contrast keeps the frozen matched 650M-token CE-vs-KD row. Cached targets are replayed 1, 2 or 4 times only in an exploratory arm (fresh-20 / replay-2 / replay-4 / CE control at 50M exposures, nested position sets); the repeated-CE literature (4 epochs ~ unique data) is not evidence for replayed teacher targets. The primary dose-response measurement after the pause lifts: paired-seed BPB gain per additional usable teacher position from 10% to 30% usable coverage, read at equal student tokens and at equal total GPU-hours.

## 5. Evaluation (rows T3-1..T3-5)
- Primary metric: shared-byte reset BPB on identical UTF-8 spans (`experiments/teacher_transfer_v1/shared_byte_bpb.py`, 51 tests). Window budget must be below 1,017 bytes so the 8K arm stays under the 256-token context cap; choose it from per-arm 99th-percentile tokens on permissible validation material BEFORE reading any quality number.
- Paired seeds, exact sign-flip, alpha spending 0.03125 at the middle look and 0.01875 at the final look, minimum practical gain 0.01 BPB, 2,500 documents (the 1,024-document row is an ablation).
- Evaluation set overlap (MEASURED-CPU, `2026-10-25_stage_b_final_independent_check_v1.md`, commit e3c087f7): 79 of the 2,499 final-set documents (4.3% of bytes; books 71, science 7, question-and-answer 1) share 80 or more distinct 13-word shingles with `g4a_final`, a corpus the student arms may train on (UNKNOWN until the student corpus is fixed). PROPOSED: score the confirmatory contrast on the set without those documents and report the full set beside it, threshold fixed now (the pipeline's existing decontamination rule), and run the same scan on the exact student training shard list before freezing. Teacher-only scoring is not affected.
- Headline score = pooled bits over pooled bytes (63 documents are under 1,000 B); the encyclopedic arm is one site, so bootstrap over pages, not documents.
- Cross-tokenizer comparisons only in bits/byte; a tokenizer change before the pair invalidates the 8K baselines (so the pair stays on ONE tokenizer).

## 6. Teacher and tokenizer
- Teacher: PENDING the teacher-selection Stage A/B receipts (priority list: Qwen3.5-35B-A3B-Base, Nemotron 3.5 Lightning Base, Gemma 4 26B-A4B; efficient challengers LFM2.5-8B-A1B-Base, OLMo-Hybrid-7B). Stage B final hashes confirmed 10-25: manifest 0ffd757a..., docs bc53d3cb..., receipt 727c6958... (my independent structure check passed; see section 5 for the overlap finding).
- Tokenizer: frozen 8K stays the shipping size; the pre-registration is designed around Qwen-mix 16K with fallback 12K then 8K (owner selector 10-23); the 16K head needs the factorised-head quality test first.

## 7. Stop and redesign rules (proposed)
- Stop the cache arm if a replay, mass, conditioning or alignment check fails, or if the projected-mass lower percentiles show confident labels from near-zero projectable mass.
- A pruned or ALM-style arm becomes a candidate only on reproducible BPB gains in the matched pilot; absent that, first-piece projection stays.
- A non-significant 3-seed pilot is not evidence of equality.

## 8. Open before any freeze
1. Token budget and pass plan (07): ranges now drafted in section 4; freeze them from a prospective learning-curve slope. 2. Teacher choice and the full-softmax mass diagnostic (owner-gated GPU). 3. Original receipt of the 1,320 rate (unit, denominator). 4. Disjoint document-to-stratum manifest (t64-data) if the mix is changed, and the decision on the 79 overlapping final-set documents (sidecar vs redraw). 5. Owner lifting the KD pause. 6. Whether the frozen BPB window budget and the 5-vs-8 seed count are set from a prospective variance estimate.
