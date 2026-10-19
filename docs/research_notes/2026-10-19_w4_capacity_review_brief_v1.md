# W4 senior capacity review brief v1 (2026-10-19; DRAFT, not frozen)

Owner-authorized reviewers (selector 15:3x 10-19): GLM-5.3 Full on the Mac (slot tentatively 7:30-11:00 PM PDT via GLM-Mac Lead),
Codex Sol 6.1 xhigh (`gpt-6.1-sol`, web), ONE scoped Cloud Fable 5 run (paid; one run only; cost recorded in the ledger).
Owner selector ~16:25 (relayed by the T64 Lead): "Add Flash to review (Recommended)": GLM-5.3 Flash is the 4th reviewer (local, no paid
inference). All FOUR get the byte-identical text (same sha256), blind to each other. Grade per question in `ULTRA_DECISION_LEDGER.md` (pattern: 10-19 13:30 merge: points only it found / wrong claims / acted on);
the Flash-vs-Full graded comparison also goes to the z-agent Lead for `ops/fleet/model_fit.json`.
Pre-registered predictions (Q2, Q4, Q5c) are graded later against proxy runs and physical probes; reviewers never see results.

STATUS: questions drafted 16:0x PDT; fixed facts + W1 Pareto table + candidate list C1-C5 are inserted after the W1 calculator
(`2026-10-19_luna_task_w1_capacity_candidates_v1.md`) and the RSP ceiling plan land. Freeze = commit + sha256, then send.

## System

You are a senior ML-systems reviewer for a tiny-language-model project that runs on a real Nintendo 64. Be concrete and quantitative.
Label every number MEASURED (from the brief), DERIVED (your arithmetic from MEASURED numbers; one line) or HYPOTHESIS. Do not restate
the brief. English-only data policy is fixed (no code, math or non-English). Answer only the questions asked, in order, within the
word caps. Prefer rejecting an idea with a reason over listing many. Cite a paper only if you are confident of authors and year.

## User

### Fixed facts
(TO INSERT: model L255; L257/L258 results; hardware budget table from W0 with labels; stage split; simulator coverage; W1 Pareto
table; candidate definitions C1-C5; training compute and proxy ladder.)

### Questions (total cap 2,500 words)

Q1 (300 words). Rank the candidate families by expected product-quality gain (knowledge MC, free-form factual, instruction
following) per ms/token at 1.0 tok/s: (a) wider/deeper resident dense, (b) streamed unshared FFNs / streamed core groups,
(c) top-1/top-k MoE with streamed experts + shared expert, (d) lookup memories (Engram rows, per-layer embeddings), (e) INT2/ternary
weights, (f) CPU+RSP concurrent GEMV, (g) RSP kernel redesign, (h) multi-token verify / speculative decoding. Name your top 3 and the
ones to drop, each with one reason.

Q2 (pre-registration, table only). For each candidate C1-C5 vs L255 at matched data and 2.8B tokens: val NLL delta (point + 80%
interval) and MC600 acc_norm delta (point + 80% interval). Also: at which proxy budget (50M / 200M / 650M tokens) does the ranking of
C1-C5 first match the 2.8B ranking?

Q3 (250 words). L257 (FFN 1024 -> 2048) improved val NLL by 0.068 but MC600 acc_norm moved -0.030 [-0.060, +0.002]. What does this
imply for where extra capacity should go (dense FFN vs experts vs lookup memory vs depth), and what single experiment would
discriminate the explanations?

Q4 (pre-registration + 250 words). The INT4 GEMV runs at 120.7 MMAC/s (24% of the 500 M MAC/s vector-issue peak). Predict the
best achievable sustained INT4-weight MAC rate (point + 80% interval) for: per-row-scale symmetric INT4; batch-4 GEMM (4 activation
columns per weight unpack); INT2. Which hardware lever moves the Pareto frontier most, and what does it require of training?

Q5 (300 words). Streaming and SDRAM: (a) routing source for streamed experts (token-ID hash, previous-token, early-layer, at-layer)
given that PI fetch must hide behind compute; (b) split of the ~56 MiB free SC64 SDRAM between Engram rows and experts;
(c) pre-registration: does top-1 MoE with a shared expert beat the equal-active-MAC dense control at 2.8B tokens (probability)?

Q6 (150 words). The 512 MB SD card: random 512 B read 793 us p50 and it serializes with PI DMA; bulk SD -> SDRAM 22 MB/s. Is any
use worth building (e.g. prompt-time staged expert/topic banks), or should SD stay out of the model?

Q7 (200 words). Simulator: which two frozen-prediction physical experiments give the most decision value for choosing among C1-C5?

Q8 (200 words). What are we most likely missing (architecture, training recipe or data) for a 10-100M-parameter English assistant
under these limits? Give at most 3 items, each with a cheap test.
