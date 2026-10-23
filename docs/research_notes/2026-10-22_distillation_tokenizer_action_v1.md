# Distillation now: teacher-informed tokenizer and adaptation trial
**SUPERSEDED MODEL SELECTION:** Owner subsequently says “That’s an older model, intercept and use at least 3.8” and “Probably should use a model with Engram at least right? Or something similar?” The Qwen3.5 execution plan below is historical and must not run. WRX intercepted before launch; preparation only. Current candidate is Qwen3.8-Flash-Next (learned bigram/trigram memory), with Qwen3.8-27B as a smaller control. Private trial TEACHER_38_OVERRIDE.md holds source checks and revised preparation boundary. New model-specific resource/logit/adaptation feasibility is required; old0.8B VRAM/rate bounds do not apply. Audit memory-table hash inputs and token-ID/segmentation effects before promising tokenizer-transplant retention. Untouched-teacher cross-tokenizer KD avoids changing teacher memory and remains a candidate. No teacher has been loaded or trial queued by codesign.

2026-10-22, t64-codesign, lane C/M interface. Owner exact: “What about distillation? I think we need to start trying that right away, including ensuring our tokenizer is optimal, and adjusting a carefully selected teacher model to use that tokenizer. How can we choose the right tokenizer definition, informed by the models we want to use as teacher? Can we match a large number of tokens and only redefine some?”

## Immediate action
Proceed without waiting for GLM or complete256 runtime:
1. Current8K student + untouched-teacher KD: recover existing40-cache/smoke receipts, verify projection/tail/conditioning/replay, then advance existing B2/persistence plan under host admission. No redundant smoke or full cache before measured forward cost/target quality.
2. Teacher-tokenizer adaptation: current8K versus already-built Qwen-derived8K/12K, CPU screen then short converted-teacher quality pilot. Preserve original pretrained teacher and adapt an isolated copy. This instruction supplements untouched-teacher-first with an explicit adaptation trial, not a teacher trained from scratch.

Training lead owns existing scientific arms but is Claude-quota paused; WRX host receives exact steering + bounded existing-code task for admission/execution. No paid worker/cloud/API/rental authorized.

## Existing evidence, not yet an optimal-tokenizer verdict
Stage0 receipt2026-10-19: current8K has7,804 exact Qwen entries (95.26% vocab),387 expanded and1 special. Frequency-weighted exact tokens97.93% FineWeb /97.04% wikitext. These are token-string matches, not retained teacher quality or canonical segmentation equality.
Qwen-subset receipt2026-10-20: parent-closed Qwen8K emits only Qwen text tokens but bytes/token falls3.4% FineWeb /6.8% wikitext versus current8K. Derived12K recovers that gap (+2.8%/+0.07% bytes/token);16K compresses further but costs a larger student head. Small dated CPU samples only; refresh on admitted train mix/disjoint eval.
Naive “keep all matching tokens; replace only387” cannot fit at8K under Qwen's merge graph: retained entries require595 missing merge ancestors. The old ID-preserving variant kept6,151 IDs and changed2,039 despite100% teacher membership. Overlap alone is not a tokenizer.
Stage3a already ran: converted0.8B + ALM/LoRA, mb4 measured5,415tok/s and10.49GB peak. Its100-step loss decline proves operation, not preserved teacher quality. Reuse receipts; don't rerun a speed demonstration.

## Selecting definition and teacher
Pin byte-semantic vocab, dense ID remap, merge ranks/closure, normalizer, pretokenizer, byte fallback, specials, decoder and library version. Test numbers, whitespace, Unicode/combining marks, punctuation, code and chat markers. TeacherNFC versus current no-normalizer is an explicit decision; normalized round-trip is not original-byte identity.

Choose teacher on relevant quality, license, reliable local logits, actual cost and distillability. Existing pinned Qwen3.5-0.8B is a pipeline/control candidate;2B is a quality challenger. Reuse0.8/2/4B baseline receipts, compare identical raw-byte contexts and held-out outputs, not token perplexity across vocabularies. Larger is not automatically better for this small student.

Rank tokenizers jointly by compression/long-tail behavior; frequency-weighted teacher overlap and boundaries; converted-teacher BPB/task retention; student KD gain at matched raw text/compute; student head/cart/RDRAM/context cost. Start current8K + teacher-derived8K/12K;16K CPU reference only initially. Optimize for primary teacher and admitted domain mix, not intersection across unrelated teachers. Vocabulary change also changes trained student embeddings and token-ID-based Engram assets: never relabel an existing checkpoint/cache/corpus as compatible.

## Transfer and approximation limits
Copy shared tokens' input/output rows with explicit ID remapping; integer IDs can differ. Initialize new tokens from original pieces using existing FVT mean baseline; preserve tied/untied heads and special semantics. FOCUS/ZeTT alternatives require actual architecture support. Restricting vocab changes softmax normalization; different segmentation changes hidden histories/positions. Copying most rows does not guarantee unchanged behavior.

Current first-piece full-softmax KD projection is an approximation. Encoding teacher-token bytes in isolation may differ from encoding in context; multiple teacher tokens can compose one student token, and forced segmentation changes teacher histories. The earlier principal note's “rare strict-prefix only” claim is NOT established by95% vocab overlap. Keep current method as a measured control; diagnose boundary/chunk-aligned ALM on numerals, whitespace and unmatched high-probability continuations before concluding KD itself fails. Preserve tail/conditioning checks.

## Bounded WRX trial
Read exact OWNER_AUTHORIZATION.txt before GPU work. Reuse existing code/scripts, models, tokenizers and environments; no new runtime/service. Host owns idle4090 admission, disk floors and no preemption.
CPU: verify pins/byte semantics, refresh relevant compression/coverage using admitted train-only samples; locked eval is not tokenizer-training data.
GPU: inspect existingKD40 and Stage2/3a receipts first. Baseline converted0.8B at zero updates and after at most1M target tokens each for current8K and best teacher-derived candidate (8K or12K after CPU screen), max1 total admitted GPU-hour. Match raw training documents/byte exposure and report actual target counts; stop earlier on token/time ceiling. Existing ALM embeddings + recorded LoRA policy, same optimizer/capacity. OOM/NaN/replay/alignment fault stops/preserves. No full1B conversion or larger-teacher adaptation yet.
Finish: actual receipt paths; teacher/tokenizer pins/reason; original/converted-before/converted-after BPB on identical held-out bytes; small same-prompts task/termination/calibration check; overlap/boundaries; throughput/peakVRAM; exact adaptation policy; next KD action. Pilot is feasibility evidence, not optimality/adoption proof.

## Primary sources checked October22
FOCUS2023v2 https://arxiv.org/abs/2305.14481 uses overlapping-token combinations to initialize new embeddings, studied XLM-R, not automatic Qwen support.
ZeTT2024v2 https://arxiv.org/abs/2405.07883 learns tokenizer-conditioned embedding transfer; architecture-specific support and extra training matter.
Maintainer https://github.com/bminixhofer/tokenkit provides FVT initialization and ALM training; mostlyJAX plus PyTorch guide. Reuse current tested PyTorch path, no Windows stack migration.
X-Token2026 https://arxiv.org/abs/2605.21699 demonstrates unmatched important tokens/conservative matching can harm KD. Diagnostic motivation, not Tensor64 result.

Validation:14 existing parent-closure/row-transfer/ALM CPU tests PASS1.66s; no real teacher quality measured this session. Raw output Private training_panel/distillation_tokenizer_20261022/cpu_checks.txt. Python is the existing PyTorch/tokenizers ML ecosystem; no new fleet helper.

Fresh CPU vocab verification: current8K exact7,804/expanded387/special1; teacher-derived8K exact8,191/expanded0/special1; derived12K exact12,287/expanded0/special1. Same teacher tokenizer SHAfe000e3e… recorded in all three outputs. Coverage-only does not load a teacher, evaluate text segmentation or validate KD quality.

## Host preparation boundary
WRX reports GPU1 idle snapshot and requests preparation only, no start/queue; GPU0 training/GPU2GLM excluded. Detailed private GPU1_PREP.md + PREP_RECEIPT.md now prepared: current8K versus teacher12K, two sequential30-step ALM pilots on matched common training excerpts, per-variant983040 nominaltoken ceiling,60min aggregate ceiling, prior mb4 VRAM/rate explicitly separated from forecasts; zero/step15/step30/export and same-byte original/zero/final evaluation. Outstanding dataset/pin/zero-export preparation is explicit. Future launch requires fresh GPU ownership/admission; idle snapshot is not a lease. No compute queued/launched.
