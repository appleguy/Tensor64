# Tensor64 independent reviewer: STAGE B source expansion and synthesis

This prompt is for the second, separately authorized turn AFTER your STAGE A baseline response has been saved outside the session with a cryptographic SHA-256. It is the SAME substantive question for Opus 5.5 xhigh and ChatGPT GPT-6 Extra High. Do not initiate Stage B if you cannot confirm receipt identity for the finished Stage A result. Never replace, retract, or silently rewrite the baseline.

Baseline source: EVIDENCE_PACKET_v1.md, 38,369 bytes, SHA-256 4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6.
Baseline question: BASELINE_REVIEW_PROMPT_v1.md, SHA-256 6d73e6b748cf3f80fb425b5ec2c88f41d3aadb60cb2c441aab05fc3698c04309.
Your sealed Stage A answer: supply YOUR MODEL'S exact document ID/path and SHA-256 before this prompt is released. Do not use another model's baseline in place of your own.

## Stage B expanded research, only now allowed

1. Read the actual private GitHub repo appleguy/Tensor64 on main and verify current HEAD; inspect AGENTS.md, SPEC.md, current program status, the 16K architecture, tokenizer and training sources, exact exporter and allocator paths, numerical runtime/Engram, SC64 telemetry provenance and simulator evidence. Do NOT clone the repo again on the user's Mac Pro.
2. If available and authorized, use Remote Desktop Commander read-only on Scotts-Mac-Pro.local, device ID 3ba7417a-46df-423e-b34d-8bf3a5f308ca. Before touching Paperclip, read /Volumes/NVM/Paperclip/AGENTS.md and README.txt. Read live Paperclip issues and their real evidence, not obsolete handoffs: SCO-335 (review collection), SCO-334 (night-surge salvage, includes incomplete provenance), SCO-330 (original 12+ adversarial edge-case question, UNSENT), SCO-292, SCO-295, SCO-296, SCO-301, SCO-302, SCO-303 and SCO-309.
3. Read OTHER completed prior review outputs only in Stage B: Sol xhigh SCO-157; Astra xhigh SCO-155; Argon High SCO-335#document-senior-review-argon-high-v1; GLM Maya-L Low and xhigh reviews in SCO-335; earlier ChatGPT Pro SCO-71; and only a verified completed DeepSeek report if one exists. Read the frozen overnight salvage delta SCO-335#document-senior-overnight-salvage-delta-v1; do not classify unattributed Astra protobuf strings as completed assistant answers. Note each review's source cutoff and exact evidence class.
4. Compare current deployed and dirty-source artifacts by hash/line/commit where possible. Separate observed physical console measurements, HOST tests, SIM estimates, ANALYTIC accounting, model ADVICE, and unknown. Do not accept process success as scientific evidence.

## Expanded analysis questions

- Is the current 16K-token top-1 MoE + Engram-v2 + looped student + rank-128 head still the best approach after genuine bytes/latency/quality tradeoffs? Compare at least three matched alternatives (simplified MoE, compact dense/shared-loop, streamed head/embedding or reduced Engram) within comparable compute, ROM+SD, data and output quality.
- Recalculate strict RDRAM <= 7,597,480 B vs physical 8,388,608 B: 256-context resident/double modeled 9,551,768 B; closest 128-context streamed-head/single-bank 7,618,456 B (+20,976 B before unknown journal and runtime); 256 streamlined/single 7,966,616 B. Require exact executable code/BSS/stack/heap, 20+ KV rings and full routing/Engram/speculation/rollback, DMA/cache aligned buffers and real packed cartridge/save map. NOBITS synthetic linker placeholders are NOT actual trained-model deployment evidence.
- Account for actual PI (~14,795,024 B/output scenario), RSP/SP, VR4300, SD/Engram fetch, cache/coherency and overlap for >=1 useful committed token/sec. Calibrate against correctly bounded physical traces, never treat an isolated tile or Q6 re-verified 256 samples as whole-model output.
- Reconstruct numerical ABI and teacher/data transfer: 248,320-way source teacher to exact 16K student, overlapping byte prefix events, complete EOS mass, top-k residuals, route ties, FP/int4 quant parity, clean train-family disjointness and locked-eval boundaries. Define the minimum public-safe quality/latency evidence.
- Evaluate accepted/speculative multi-position token progress, MTP, expert union traffic, state rollback, and whether any novel strategy wins over a genuinely correct M=1 baseline.
- Cross-examine the original SCO-330 request for exactly THREE feasible architectures and at least TWELVE adversarial failure signatures with deterministic acceptance tests. Preserve any unique, still useful constraints from that question.

## Required Stage B response

Part I: **Revision ledger**. Start with your own frozen Stage A recommendations. For EACH materially changed conclusion, say "retain", "strengthen", "weaken" or "reverse", show the exact additional source that changed it and its date/hash, the new experiment, and any new unknown. Do not back-edit Stage A.

Part II: **Current-state source audit**. At most 3,000-5,000 words. List 8-12 highest-value next actions ranked by information gain, resource cost, falsifiable success/stop threshold, existing owner/issue, and whether CPU-only now, GPU, SC64, paid, or other approval. Include a table of matched architecture geometry, peak resident bytes, PI/SD bytes and complete output-token timing, with unknown cells labeled UNKNOWN.

Part III: **Adversarial tests and disagreements**. Provide exactly THREE feasible architecture/schedule candidates and >=TWELVE corner cases with observable failure and deterministic rejection checks. Compare Sol, Astra, Argon, GLM Low, GLM xhigh, your own Stage A, and any accepted subsequent review; identify stale assumptions and incomplete physics acceptance.

Part IV: **Synthesis decision**. Pick ONE immediate low-risk, decision-changing experiment, three plausible pivots, and thresholds that would reverse your architectural recommendation. Separate novel insight from repetition and estimate where faster progress is realistically possible.

Part V: **Provenance**. State effective model and effort (only if verified), Stage A sealed SHA, frozen packet/prompt SHA, repo commit, current issue snapshot timestamp, hashes of newly examined artifacts, documents not available, and all unconfirmed assumptions.

This is a read-only advisory review. No code edits, console upload/reset, model/GPU service changes, training, GPU reservations, protected eval/corpus access, unapproved provider sends, external paid API, browser automation or modifying existing tasks. Work in current authorized cloud workspace; do not change local files or existing agents. If a cloud environment lacks access, describe exact limits rather than asserting a source was read. All owner-facing Paperclip links should use https://Scotts-Mac-Pro.local/SCO/issues/SCO-N; that origin is private and may only be reachable through the user's Mac and verified local CA.

At the end return the complete Stage B review, with a distinct file/record and hash. A later CROSS-MODEL comparison should use SEALED Stage A and Stage B outputs, not rewrite them.
