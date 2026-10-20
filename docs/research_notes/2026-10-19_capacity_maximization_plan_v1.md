# Capacity maximization plan v1 (2026-10-19 15:21 PDT; owner P0)

Owner ask (verbatim in the principal cursor OWNER ASKS block, 14:5x 10-19). This doc is the tracker; the cursor points here.
Restart rule: read the Q tracker first, then the workstream rows whose status is not DONE.

## Why now (what we already know, all MEASURED-PHYS unless marked)

> **CORRECTIONS 2026-10-19 22:5x PDT (assumption audit 9c2447e rows 4, 7, 9, 10, 13; the bullets below are the 15:21 text, kept for
> history; read these first).** (1) L257 "SIM 615 ms" and "+0.32 MiB" are WITHDRAWN: that figure used a factorized head the config
> lacks; as trained (full tied head) L257 is 653-661 ms and 9.0-9.3 MB RDRAM, so it does not fit (ledger 172-173). Time headroom is
> still real for L255 (~440 ms). (2) CPU scalar C GEMV is 4.3 / 3.6 MMAC/s INT8 / INT4 (ROM 2 v4, ledger 177), not 9-13; router
> priced at 4.3 (matches MoE v2.3 router timing within 0.01 ms). (3) SD is measured: random 512 B read p50 0.889 ms, p99.9 1.19 ms;
> 8-read token 6.93 ms p50 / 7.78 ms max; SD and PI serialize additively (SD tail v2, ledger 177/183). (4) SC64 headroom: "~22 MiB
> free" is relative to the 1x Engram table (35.65 MB); L255's 1.5x table (53.5 MB) leaves ~-0.8 MB of the 58.7 MB budget, so more
> SDRAM use needs the table on SD (C1). (5) Simulator validation is per family, not one sentence: held-out MEASURED-PHYS (ledger
> 22:30): resident ctrl -0..-2.1%, X6 FFN 1344 -2.2%, Engram-on-SD -1.5% PASS; X5 ping-pong +38% FAIL (schedule overlap + per-transfer
> cache maintenance); MoE -13% FAIL (experts over-charged). SIM v2.3 fixes + new-geometry held-out ROMs in progress (tasks f484d24).

- Time budget: target 1.0-1.5 tok/s = 667-1000 ms/token. Measured decoder: 439.8 ms/token (SOL5 default GEMV, FFN 1024,
  3 layers x 4 loops). L257 (FFN 2048) SIM 615 ms. So 1.1-2.3x of the per-token time budget is unused.
- RSP: exact INT4 GEMV at ~121 MMAC/s. RSP vector peak is 8 lanes x 62.5 MHz = 500 M 16-bit MAC/s (ANALYTIC), so we run at
  ~24% of peak; INT4 unpack sets a lower but unknown practical ceiling. Audit 10-17 found only ~2.7 ms/token of safe savings in the
  current kernels, so a bigger gain needs a different kernel design, not tuning.
- VR4300 CPU: does orchestration, quantization, epilogues, and waits on the RSP (CPU_RSP_WAIT stage). No CPU/RSP split of the GEMV
  work exists.
- PI bus: 14.76 MB/s at PWD 5. A streamed-weights probe (SOL5) moved 1.6 / 3.2 / 6.3 MB/token at 97-99.7% overlap (+57 / +116
  / +238 ms/token). Today's models stream almost nothing per token; at 1 tok/s the PI could carry ~10-14 MB/token
  (= 20-29M INT4 params read once per token) on top of the resident model.
- RDRAM: 7.60 MB high-water rule; L257 leaves +0.32 MiB, so resident growth is nearly over. Streaming is the only path to more
  unique parameters.
- SC64 SDRAM: 64 MiB, no bank switching. The INT4 Engram table (67-101M params, ~34-50 MB) lives there today; whatever is left is
  free for streamed dense/expert weights.
- MicroSD: an SD Engram tier is designed (10-16 doc, 8/8 host tests) but not measured on hardware for throughput/latency at
  production row sizes. 512 MB could hold ~1B INT4 lookup params.
- Simulator: the e2e stage model predicts ms/token within 3% and RDRAM within 32 B on one held-out config (6 loops, FFN 1536).
  Validated only for resident dense, FFN 1024-1536, loops 4-6. Streamed weights, MoE routing, SD lookups, lower-bit weights and a
  CPU/RSP split are NOT validated.
- Prior senior review (Sol, 10-18) recommended freezing the architecture. It used the wrong 25M param count and did not analyze
  hardware headroom, so that recommendation is reopened here.
- L257 (2x FFN) gave val NLL -0.068 but MC600 acc_norm -0.030 [-0.060, +0.002] paired: capacity helps text modeling, but where
  capacity goes matters for knowledge/IF. The design question is which params, not just how many.

## Q tracker (one row per owner question; never drop a row)

| Q | Owner question | Workstream | Status |
|---|---|---|---|
| Q1 | Make the model larger/more capable before much more detailed training? | W1 + W6 | OPEN: W0 says yes, room exists (Q2-Q4); W1 picks how. Co-design Lead 15:49: W1 calculator + Pareto + MoE-history task running (Luna 1f93); 17:05 (ledger): CANDIDATES PICKED C1 Engram 4x/12x on SD, C2 MoE 8/32 compute-matched, C3 ping-pong 2x2, C4 FFN 1344, C5 L258; all <=667 ms SIM; W5 proxy ladder agreed (2a7828f), runs after L256 (~20:15) |
| Q2 | Fully using VR4300 CPU and RSP compute? | W0 (measure) + W1 (CPU/RSP split, kernel ceiling) | ANSWERED NO (W0): RSP INT4 at 24% of peak; +66.6M MAC/token fit at 1.0 tok/s. 16:08 (ledger): cycle ledger names the gap (unpack 0.19 cyc/MAC vs dot 0.125); frozen predictions per-row-scale INT4 150, batch-k(4) 205 MMAC/s; CPU GEMV ~9-13 MMAC/s so CPU+RSP GEMV split is minor; probe ROM 1a building (bb6e); batch-k value hinges on speculative acceptance (host replay a15a); 19:15 (ledger): CPU scalar C GEMV MEASURED-PHYS 4.3/3.6 MMAC/s (INT8/INT4), below the 9-13 prior -> CPU's best use stays its own stages; ROM 1a RSP probe crash + INT2 bugs fixed, v2f running |
| Q3 | Pegging RDRAM and PI bus bandwidth? | W0 + W1 (streamed families) | ANSWERED NO (W0): PI streams 0 weight bytes/token; ~14.7 MB/token possible at 1.0 tok/s. RDRAM: only old rev4 SP-DMA curve (65 MB/s at 2 KiB, issue-to-drain); current-code RDRAM/SP-DMA/CPU-cache bandwidth under PI = probe ROM 2 building (8949); 17:05: ROM 2 physical run hung (no data); hang fix in progress (Luna c5b4). C3 ping-pong would keep PI ~91% busy (SIM); 19:15: ROM 2 v4 MEASURED-PHYS: SP DMA direct API ~327 MB/s at 4 KiB (not a bottleneck); CPU cold stream ~34.8 MB/s; PI 'pwd5' cases were really boot PWD (LAT-only write) -> v5 re-run at true pwd=5 pending; SD tail: PI 64 KiB chunks 14.76 MB/s sustained |
| Q4 | Using all 64 MiB SC64 SDRAM and SD up to 512 MB? | W0 + W1 (SDRAM/SD placement) + W2 (SD measurement) | ANSWERED NO (W0): ~22 MiB SDRAM free beyond the base Engram; SD holds ~964M INT4 params but random 512 B read = 793 us and stalls during PI DMA, so SD suits bulk staging (22 MB/s), not per-token random lookups; 17:05 CORRECTION: per-token SD lookups ARE viable at Engram's 8 lookups/token (+6.5-7.6 ms MEASURED-PHYS); C1 puts 143-428 MB on SD; C2b puts ~45 MB of experts in SDRAM; L255 as-is exceeds the 58.7 MB SDRAM budget (table to SD fixes it); 19:15: SD tail MEASURED-PHYS: 0.89 ms/read, 8-read token 6.93 ms p50 / 7.78 ms max over 12.5k tokens, SD+PI serialize additively -> C1 SD tail gate PASSED; C1 SD->cart-SDRAM driver path broken (stale bytes), use cart_card_rd_dram |
| Q5 | Need Sol 6.1 xhigh / scoped Cloud Fable 5 / more GLM Full runs on max size within 1-1.5 tok/s? | W4 | OWNER AUTHORIZED 15:3x: GLM Full + Sol 6.1 xhigh + one scoped Fable 5 run. Questions drafted (`2026-10-19_w4_capacity_review_brief_v1.md`); facts/table after W1; GLM Full slot tentative 19:30-23:00 PDT; 17:05: W4 brief frozen 0898b3e (sha256 in ledger) and sent to Sol 6.1 xhigh, GLM Full (Mac), GLM Flash (3090, non-blocking), one Fable run; grading on return |
| Q6 | Does the simulator allow accurate iteration on more design concepts? | W2 | PARTLY NO (W0). 16:08: old stage table is a pre-SOL5 calibration (+32.7% at ctx 128; ledger L257 615 ms inherits it); W1 v2 recalibrates on SOL5 + streamed/MoE/lookup primitives (88ec); held-out physical runs follow (W2 iii); 17:05: W1 v2.1 (9ce99fd) adds MoE stream-fit costs, SD lookup and SD/PI serialization; still no held-out physical case per family (W2); 19:15: new held-out physical evidence: SD tail (6/8 frozen inside), ROM 2 v4 (10/74 inside: SP DMA and CPU GEMV priors wrong in opposite directions); simulator terms to update: direct SP API surface, CPU GEMV kernel-specific rate, SD 0.89 ms/read; 19:40: SD + router terms updated (0deb92b, all W5 arms still <= 667 ms); held-out plan ROMs for X6 + Engram-SD, X5 ping-pong, X3/X4 MoE dispatched (a771a23); predictions frozen per ROM before each HIL run; 20:25: ROM A HELD-OUT PASS (MEASURED-PHYS, frozen b7a7b53): ctrl -2.1%, X6 -2.2% (delta +65.1 vs +66.8), Engram-SD -1.5% (read term +37% from a CRC in the timed window); X5 ROM v1 rejected (non-SOL5 base), v2 building; MoE ROM building 22:30 W2(iii) HELD-OUT DONE, all 4 W5 families (ledger 22:30): X6 -2.2%, Engram-SD -1.5%, ctrl -0.0..-2.1% PASS; X5 ping-pong +38.3% / +39.0% FAIL (overlap term; prior +9%); MoE v2.3 x3/x4/x3sd -13.1/-13.5/-12.2% FAIL (cpu_row_element term over-charges slot-resident experts; prior +2%); code layout (I-cache alias, +67 ms) is a SIM blind spot. Next: fix the overlap and MoE terms, add a layout guard, re-validate on held-out. 23:30: SIM v2.3 (494c7c1) X5 held-out on new geometry: depth-1 -1.7%/-1.1% PASS, ring -10.07% FAIL (over-predicts PI idle); cache-op mechanism confirmed (ledger 23:30). MoE v3 next. 00:0x 10-20: SIM v2.3 MoE held-out on new geometry (top-2 x 256 / top-1 x 768, frozen e7494b8): t2 +6.7%, t2_cr +5.5%, x3w +4.7%, ctrl +0.7%, all PASS, all bit-exact; SIM now optimistic (cache pass 5.34 ms/MB both paths, expert stages +~24 ms; ledger 00:0x). Both failed families now pass held-out except the X5 ring term (-10.07%). Next: Pareto v3. |
| Q7 | N64 reset needed? | W2 (physical validation) | NOT YET: needed when W2 physical runs start; ask then; 17:05: ROM 2 hung; session teardown AUX-rebooted and `scripts/sc64_console_reset.py` verified the console responsive at 17:06 (SCv2); no owner reset needed so far; 19:15: crash recovery now covers cpu/rsp/assert/assertf (accepted on console); ROM 1a v2d RSP crash auto-recovered without owner reset |
| Q8 | Researching broadly enough: prior art on architecture AND training data? | W3 | VERIFIED + WIDENED (7fb4c0a, ledger 16:08): card errors mostly dates; DCLM-Edu recommendation overstated (W3b); 9 gap areas + top-10 new ideas; Lead spot-checked Allen-Zhu 3.3 and ParetoQ abstracts. Ideas feed W1 (per-loop deltas, PLE/SCONE, hash-routed expert, INT2) and W7 (domain markers, rephrase) |
| Q9 | Using available compute effectively for experiments? | W5 | ANSWERED (d631c78): no lane history kept; 2.8B runs = 5.3 GPU-h each; adopt proxy ladder 50M/200M/650M; add scheduler receipts |
| Q11 | OWNER 15:3x: "put the pedal to the metal for maximizing the size and quality of our training data set ... How can you make that go as fast as possible?" | W7 | IN PROGRESS |
| Q12 | OWNER 15:3x: "Describe to me what the capacity study is and we will decide" (coordinator) | chat + selector | DONE: owner chose a dedicated lead; t64-codesign launched 15:45 (charter 2026-10-19_codesign_lead_charter_v1.md); it now owns Q1-Q8 + W1/W2/W4 |
| Q10 | Plan must survive handoff/clear | cursor OWNER ASKS + this doc + memory pointer | DONE (this doc) |

## Workstreams

W0 Budget sheet (Codex Luna xhigh; Mac only; ~1-2 h). One table per resource (CPU, RSP, RDRAM capacity, RDRAM bandwidth, PI,
SC64 SDRAM, SD capacity/bandwidth/latency): measured use per token today (L255 shape at 439.8 ms; L257 SIM), ceiling (measured or
analytic, labeled), headroom at 1.0 and 1.5 tok/s, and the source artifact for every number. Plus per-stage time split and which
units idle in each stage. Finish line: every cell has a label (MEASURED-PHYS / SIM / ANALYTIC) and a file path.

W1 Design space (Lead + Luna after W0/W3; simulator). Candidate families, each with params, MAC/token, bytes/token per bus, RDRAM
peak and SIM ms/token: (a) wider/deeper resident dense up to the time budget; (b) streamed unshared FFNs from SDRAM over PI;
(c) MoE with streamed experts (top-k per token; experts fetched once per token, reused across loops); (d) per-layer embedding /
memory-layer / Engram lookups in SDRAM or SD (params with ~0 MACs); (e) 2-bit or ternary weights (2x params per byte on PI and in
RDRAM; RSP unpack cost); (f) CPU+RSP concurrent GEMV split; (g) RSP kernel ceiling study (what blocks 500 MMAC/s). Finish line:
a Pareto table params-vs-ms/token at 1.0 and 1.5 tok/s, and 3-5 candidates picked for GPU proxy training.

W2 Simulator fidelity (Lead + Luna; then physical). (i) coverage audit: which W1 families the stage model can predict, and where
it extrapolates; (ii) extend the stage model with streamed-PI, MoE gather and SD-read primitives from the existing SOL5 stream
probe and SD harness; (iii) FROZEN held-out predictions for 2 new candidates, then physical runs (needs the console: Q7, ask the
owner for a reset/AUX then). Finish line: each chosen family has a held-out residual <= 10%.

W3 Prior art (Codex Luna xhigh, 2 parallel cards, primary sources only, dated, opened links). (a) Architecture for tiny/
edge LMs under memory/bandwidth limits: streamed and flash-resident weights, MoE at small scale, memory layers / product keys /
per-layer embeddings / n-gram Engram-style memory, looped/recurrent depth, low-bit (ternary/2-bit) QAT, tokenizer size for tiny
models; what each claims at our scale and what transfers to N64 constraints. (b) Training data and recipes for 10-100M models:
pretraining corpora and filters, synthetic textbook/story data, distillation from large teachers, data repetition limits,
tokens-per-param at this scale, curriculum/annealing. Finish line: ranked list of ideas with expected effect, evidence label, cost,
and a "what we already do / tested" column checked against the ledger.

W4 Senior analysis (after W0+W3; blind parallel reviewers, merged and graded per question like 10-19 13:30). Brief = budget sheet
+ W1 draft + prior-art cards + ledger facts (11.4M dense, L257 result). Reviewers: GLM Full on the Mac (local, free; needs the
Mac model window) + Codex Sol 6.1 xhigh (owner selector) + optionally one scoped Cloud Fable 5 run as adjudicator/red team
(paid; owner selector). Each pre-registers predictions on the W1 candidates so we can grade them later.

W5 Compute effectiveness (Codex Luna high; read-only on WRX80). Last 7 days of queue state/progress logs: per-lane busy/idle
hours, gaps between jobs, tok/s and MFU estimates, evals that block training lanes, failed/rerun waste, Mac and 3090 use.
Then a proposal: proxy-scale ladder (short runs at 2-3 sizes to rank W1 candidates before full 2.8B runs), eval offload,
lane plan with the Qwen labeling claim. Finish line: numbers per lane + a ranked list of changes with hours saved.

W6 Gate on "much more detailed training". The 10B line (L256) continues as running. Before any new 10B decay branch, big SFT/DPO
sweep or corpus-scale spend on the current architecture, the W1/W4 decision lands (target: within ~2 days). Small IF/DPO arms
already queued continue (they test the post-training lever, which transfers to any base).

## Execution

- Dispatch now: W0, W3a, W3b, W5 as four Codex Luna tasks via zd (Luna is the owner's preferred worker; Claude quota is the
  constraint). One background wait for the batch. The Lead reviews each output and updates this tracker.
- Then: W1 draft + W2 coverage audit (Lead with one Luna), then W4 brief and reviewers.
- Records: decisions in the ledger; this doc's Q tracker updated on every status change; cursor OWNER ASKS row points here.

## W7 Data acceleration (owner P0, 15:3x)

Why slow so far (Data Lead cursor): Mac-based, paused repeatedly for tape physical runs, RSS caps (4-6 workers), Qwen pilot
bumped, a silent fetch death (1 h), serial single-agent pipeline on Sonnet. Now on WRX80 (16C/32T TR PRO 5955WX, 22% load at
15:40) but dedup runs 6 BelowNormal workers.
Levers: (a) WRX80 data workers 6 -> ~20 threads (needs WRX80 Lead OK; GPU dataloaders keep the rest); (b) bulk quality labels from
existing classifier scores (FineWeb-Edu int score, DCLM fastText) as metadata, Qwen/LLM labels only on a calibration sample, so
labeling leaves the critical path; (c) fetch the 150B superset shard list now, parallel streams straight to WRX80, not after G2;
(d) parallel Luna workers on independent pieces (G3 fetch/screen, root + locked-eval builder, receipt tables, trainer support for
50B roots); (e) decide data choices with matched proxy runs (50-200M tokens, 0.08-0.32 GPU-h/arm, data card #2) instead of 2.8B runs;
(f) recover the 24% G1 dedup loss (in progress, g2_dedup_v2). Owner selector on staffing/levers asked ~15:45.
