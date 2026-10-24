# Task: broad, requirements-first survey of open-weight teachers for Tensor64 knowledge distillation

**Ask.** Find the best candidate teacher language models for logit distillation into Tensor64's tiny N64 student, from ALL open-weight releases in the window below, not from names in this repo. Return a screened, ranked, source-backed table plus an audit log. Owner words that set scope (2026-10-23): "Maybe don't worry about >=3.8 even though I said that, if you can find any better teacher model available. Consider everything that could be appropriate." / "Don't just use Gemma because I mentioned it, how can you conduct a broader survey of potential options?" / "I would like to use a model released in the last 6 months if possible, no older than 9 months".

**Window.** Today is 2026-10-23. Prefer release on/after 2026-04-23; hard floor 2026-01-23. Record release date + source (HF `createdAt`, vendor announcement, tech report) per candidate. Older models go only in an "excluded (too old)" table with date.

**What the teacher is used for (read first, 10 min max):** `docs/research_notes/2026-10-22_distillation_tokenizer_action_v1.md`, `2026-10-23_teacher_route_cost_v1.md`, `2026-10-23_kd_teacher_conditioning_v1.md`. In short: teacher-forced SCORING of text windows (prefill, not decode), read full-vocab next-token logits, project to our 8K student vocabulary, store top-32 + tail once, reuse across many student arms. Decode speed is irrelevant; scoring throughput and logit access matter. Baseline to beat or match (REPORTED by us, MEASURED on one host): Qwen3.8-Flash-Next 4-bit, 0.658 bits/byte on 48 held-out windows, top-32 projected mass median 0.973, 321 teacher tok/s on Mac M2 Ultra = ~32 h for 41 M teacher tokens.

**Hosts we own:** Mac Pro M2 Ultra 192 GiB unified memory (MLX/MTPLX, llama.cpp); WRX80 with RTX 4090 24 GB GPUs (vLLM/llama.cpp/transformers; host RAM for offload unconfirmed). Nothing else; no rental, no paid API.

## Hard gates (fail = exclude, but list in screening.csv with the failed gate)
- G1 weights publicly downloadable today (no waitlist, no API-only).
- G2 license text read from the actual LICENSE file (quote the clauses): training another model on its outputs/logits AND publishing the student and results must be allowed. Custom or "other" licenses: quote every restriction (output use, MAU/revenue thresholds, naming, pass-through).
- G3 a checkpoint that gives full-vocab next-token logits on arbitrary raw text. Pretrained/base preferred; post-trained acceptable but flag it (post-training can sharpen distributions).
- G4 fits a host above at <=4-bit: <=~20 GB weights for one 4090, or <=~140 GB incl. any memory tables for the Mac; name a runtime that supports it and any known issue (logit softcapping, MoE kernels, quantization-quality reports).
- G5 tokenizer file obtainable (tokenizer.json or equivalent; <=50 MB). Do NOT download model weights.

## Ranked requirements (score 0-3 each with evidence; weights in this order)
1. R1 Quality and soft-target richness on RAW web text: base-model LM metrics, perplexity/bpb on FineWeb/Wikipedia/WikiText if anyone published it, base benchmarks (not instruct tables), calibration/entropy evidence, signs of over-sharpened post-training.
2. R2 Cost to score 50 M..500 M tokens on our hosts: active params, weights GB, any measured PREFILL/scoring throughput (cite), runtime maturity.
3. R3 License, provenance, reproducibility: permissive, pinned revision, tech report, open data (lets us check overlap with our eval text).
4. R4 Size ladder inside ONE tokenizer family (several sizes sharing a tokenizer) so teacher size/capacity gap can be tested cleanly.
5. R5 Tokenizer facts: vocab size, algorithm, normalizer, byte fallback, specials. (We measure boundary fit ourselves.)
6. R6 Memory-augmented or MoE architecture (hypothesis only; low weight).
7. R7 Recency inside the window (tie-break).

## Method and depth bar
- Enumerate the universe yourself BEFORE opening `my_shortlist.md`: HF `https://huggingface.co/api/models?author=<org>&sort=createdAt&direction=-1` for many orgs (not a closed list: Qwen, google, meta-llama/facebook, mistralai, deepseek-ai, zai-org, moonshotai, nvidia, allenai, microsoft, ibm-granite, openai, HuggingFaceTB, tiiuae, LGAI-EXAONE, xiaomi, inclusionAI, baidu, tencent, ByteDance-Seed, stepfun-ai, MiniMaxAI, CohereLabs, arcee-ai, swiss-ai, Salesforce, ...), vendor blogs, tech reports, independent trackers for DISCOVERY only. Save `candidates.md` (all candidates found, one line each) before reading `my_shortlist.md`; then explain in one line each why every shortlist item is present or absent.
- At least 25 primary sources opened (model cards, API JSON, config.json, LICENSE files, tech reports). Secondary blogs are leads, never evidence; where blogs and HF disagree, HF wins and the conflict is listed.
- Label every claim REPORTED (vendor), MEASURED-SOURCE (third party with method), ANALYTIC (your arithmetic, show it) or HYPOTHESIS. Unknown stays "unverified"; no filling gaps from memory.
- Fact-check pass: re-open the 10 claims that most affect the ranking from a primary source and mark confirmed/changed in `factcheck.md`.
- `log.md`: queries with dates, URLs opened, dead ends.
- Iteration: I will audit and may send one follow-up with gaps; keep the thread open.

## Deliverables (all in `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/luna_survey/`)
`README.md` (what this group of files is), `candidates.md`, `screening.csv` (candidate, org, release date + source, total/active params, base available, license + quoted clause, G1..G5 pass/fail, R1..R7 scores, tokenizer URL, notes), `ranking.md` (<=1 page: top 8 with reasons; the 5 to put in a bake-off on our fixed held-out windows; what evidence would change the order), `log.md`, `factcheck.md`, `SHA256SUMS`. Plus one public summary `docs/research_notes/2026-10-23_teacher_survey_luna_v1.md` (<=2 pages, nothing private). Do not commit; I commit.

## Never
Download model weights; start any model or GPU job; call paid APIs; dispatch ChatGPT Web or other agents; write outside the output dir and the one public note; touch the dirty files in the repo; type into other panes. Authorized and required: when finished, report the path of `ranking.md` and any blocker to `t64-codesign` through zd/herdr (receipt authorized).

## Survey outcome (2026-10-23)

The requirements-first survey is complete. Its public summary is [Open-weight teacher survey for Tensor64 KD](2026-10-23_teacher_survey_luna_v1.md). The recommended fixed-window bake-off is Qwen3.8-Flash-Next as the control, Qwen3.8-27B, and Qwen3.5-4B-Base, 9B-Base, and 35B-A3B-Base. The private audit includes the HF discovery inventory, one-line shortlist crosswalk, hard-gate/license screening, source log, fact-check, and verified checksums. No model weights were downloaded or inference jobs run.
