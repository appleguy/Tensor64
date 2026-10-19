# T64 Co-design Lead cursor (Pacific time)

Herdr name `t64-codesign`; title "T64 Co-design Lead: model research + N64 co-design"; Claude Code Opus 5.5 xhigh.
Charter: `2026-10-19_codesign_lead_charter_v1.md` (owner's verbatim words). Tracker: `2026-10-19_capacity_maximization_plan_v1.md`
(Q tracker Q1-Q8 + W1/W2/W4 are mine). Decisions: `ULTRA_DECISION_LEDGER.md` (append, dated, PDT).

## GOAL BLOCK (from charter 2026-10-19 ~15:50; edited only by the z-agent/T64 Lead on priority change, lane completion or weekly review)
- **Outcome:** answer the owner's capacity question with evidence: the largest, most capable N64-native model inside 1.0-1.5 tok/s
  (667-1000 ms/token), using CPU, RSP, RDRAM, PI, SC64 SDRAM (64 MiB) and SD (512 MB) as fully as is valuable.
- **Finish line:** (1) W1 Pareto table params vs ms/token at 1.0 and 1.5 tok/s, 3-5 candidates picked for GPU proxy training;
  (2) W2 each chosen family has a held-out physical residual <= 10%; (3) W4 GLM Full + Sol 6.1 xhigh + ONE scoped Cloud Fable 5
  blind reviews merged and graded in the ledger; (4) architecture pick (target ~2026-10-21) lifting the W6 training gate;
  (5) Q8 primary-source spot-check of W3a/W3b done.
- **Constraints:** label every number MEASURED-PHYS / SIM / ANALYTIC with a path; freeze predictions before physical runs; console via
  `z-agent-tensor64-hil` (HIL lock, strict verifier), ask owner (selector) for reset/AUX; Fable = one paid run only, record cost;
  not mine: queue/lanes, evals of running arms, IF/SFT/DPO, data (T64 Lead / Data Lead).
- **Model/budget:** Opus xhigh for me; bounded coding/research to Codex gpt-6-luna xhigh via `zd send --new codex`; one background
  `zd wait` per batch; review every diff. Self-clear at ~250-300k context.
- **Review trigger:** architecture pick landed, owner priority change, or weekly review 2026-10-26.

## OWNER ASKS (O-052; every owner input -> where recorded -> status)
| When | Owner words (verbatim or exact pointer) | Recorded in | Status |
|---|---|---|---|
| 14:5x 10-19 P0 | "Is there anything we can do to make the model larger and more capable before we invest in much more highly detailed training? ..." (full text in charter) | capacity plan Q1-Q12 | Q1-Q8 mine; see tracker |
| 14:5x | "Are we fully utilizing the compute of both CPU and RSP ..." | Q2 | ANSWERED NO (W0); W1 (f)(g) quantify |
| 14:5x | "pegging the data transfer busses (both RDRAM and PI Bus)" | Q3 | ANSWERED NO (W0); RDRAM BW probe needed (W2/probes) |
| 14:5x | "using the full space of SC64 SDRAM and ideally SD Card space up to 512MB" | Q4 | ANSWERED NO (W0); W1 (b)(c)(d) placement |
| 14:5x + 15:3x | Sol 6.1 xhigh / scoped Cloud Fable 5 / GLM Full -> "GLM Full + Sol 6.1 xhigh (Recommended), Add one scoped Cloud Fable 5 run" | Q5, W4 | AUTHORIZED; brief pending (W1 draft first) |
| 14:5x | "Does our simulator allow us to iterate on more model design concepts accurately?" | Q6, W2 | PARTLY NO; W2 extends |
| 14:5x | "Let me know if you need an N64 reset." | Q7 | NOT YET; ask via selector when W2 physical runs start |
| 14:5x | "Are we researching broadly enough in terms of prior art on both model architecture and training data?" | Q8 | first pass done; my spot-check pending |
| 14:5x | "Are we using the available compute effectively for experiments?" | Q9 (T64 Lead; W5 done) | proxy ladder: I write W5 specs for my candidates |
| 14:5x | "Feel free to aggressively deploy sub-agents or even launch long-running peer agents to coordinate." | this lane | use Luna workers |
| 14:5x | "Make a plan to address all of these questions systematically without forgetting any of them, including across your self-handoff and clear window." | this block + plan Q tracker | ongoing |
| ~15:47 / ~15:50 | "it is effectively the ML Model Researcher / Co-design lead ... Should they run at Opus Extra and manage the coordination with Sol 6.1 xhigh and GLM?" -> "Yes, as described"; "Opus xhigh" | charter | DONE (this lane) |
| 16:1x 10-19 | "Do you already have a /goal set, or should you?" -> selector: "Tonight's milestone (Recommended)": owner to type /goal "By 10:00 PM PDT 10-19: W1 Pareto reviewed and committed with 3-5 candidates picked; W5 proxy specs sent to the T64 Lead for the post-L256 chain; W4 brief frozen (commit+sha256) and sent to GLM Full, Sol 6.1 xhigh and the one Fable run; ledger and Q tracker updated." | this row + STATE NEXT | OPEN: tonight's finish line (10:00 PM PDT) |
| ~16:25 10-19 (relayed by T64 Lead 16:3x) | owner selector: "Add Flash to review (Recommended)" (option: "Co-design Lead runs Flash blind on the same capacity-review brief as Full/Sol/Fable; graded per question and on predictions checked later against real runs. Local, no paid inference; needs a Mac model window or a WRX80 GPU slot.") | W4 brief header + STATE | OPEN: plan = Full on Mac in 19:30-23:00 window (tell GLM-Mac Lead this preference with the JSON), Flash on WRX80 3090 after L258 (~19:30; asked WRX80 Lead 16:4x, awaiting slot + who launches); Mac Flash after 23:00 only with owner selector (GLM-Mac Lead would ask); byte-identical brief to all 4; grade per question + predictions; send graded comparison to z-agent Lead for ops/fleet/model_fit.json |

## STATE (update in place; 16:10 PDT)
- In flight (zd): W1 v2 88ec (w2:p2K; SOL5 recalibration + calculator + Pareto; needed for W4 brief + proxy specs);
  ROM 1a build bb6e (w2:p2M); ROM 2 build 8949 (w2:p2N); spec-decode acceptance replay a15a (w2:p2P, Mac CPU light).
- Done: W1 v1 stopped at gate (stale pre-SOL5 table; MoE history in zd 1f93 baseline_gate.md); RSP/CPU plan 1a33289 approved with
  split (1b + ROM 3 deferred); Q8 7fb4c0a graded; ledger 16:08 (4a8a3c8).
- NEXT: (1) on W1 v2: review calculator diff + Pareto, pick 3-5 candidates, write W5 proxy specs and send to T64 Lead BEFORE ~20:00
  (first new chain after L256 ends ~20:15; 500-job cap); (2) freeze W4 brief (insert facts + Pareto + C1-C5), send GLM-Mac Lead the
  request JSON path + commit + sha256 (slot tentative 19:30-23:00), launch Sol (`gpt-6.1-sol` xhigh, web) and the ONE Fable cloud run;
  (3) ROM builds -> check SC64 lock, ask owner (selector) for reset/AUX only if needed (Q7), run under HIL lock, strict verify, score frozen
  predictions; (4) record cost of Fable run.
- Facts for W1 picks: L257 FFN 2048 live candidate (T64 Lead 16:10: IF +.025 at equal MC600, EOS guard miss SFT-side; not adopted
  as base). Trainer T64CSConfig expresses MoE/route sources/ping-pong cores/engram_v2/head_rank; not PLE, INT2 QAT, per-loop LoRA.
- MoE scored (T64 Lead ledger 16:35 e02fc3a; same corpus refined_v2, 1.0B tok, seed 1996, d512, 3 layers; fixed val n1024 general NLL):
  L150 Engram fullhead 4 loops 78.5M 3.1695 | L110 Engram 79.6M 3.2858 | L130 MoE 16x top-1 current-route (expert 320 + shared 1024,
  4 loops, 35.7M) 3.4215 | L120 MoE prev-token route 3.4338 | L100 dense 12.0M 8 loops 3.4598 | L140 dense randdepth 3.4944. MC600
  acc_norm: L150 .277, L130 .257, L120 .248 (chance ~.245). => MoE > dense by .03-.04 (not compute-matched); Engram > MoE by .14-.26;
  prev-token (prefetchable) routing costs only ~.012 vs at-layer routing. Family (c) live only as MoE ON TOP OF Engram (needs proxy).
  Caveat: L120/L130 reasoning-slice NLL identical 3.1724 (check before use). Raw T:\z-scratch\t64q1\direct\moe_L120_L130_score\*.json.
- GLM Full slot TENTATIVE 19:30-23:00 PDT via GLM-Mac Lead (ask only them). Sol = Codex `gpt-6.1-sol` xhigh. Fable = ONE paid run.
- Analytic notes: streamed FFN ~18.4 ns/MAC vs 8.3 GEMV-only; CPU stages 169 ms/token are the Amdahl limit for kernel speedups and
  for batch-k speculative verify; prefetchable routing; SDRAM Engram-vs-experts split.

## LOG (append)
- 15:45 PDT cursor created.
- 15:49 PDT dispatched 3 Luna xhigh tasks (commit 1293541); 15:5x GLM-Mac Lead request -> tentative slot 19:30-23:00.
- 16:0x PDT W4 brief questions drafted.
- 16:04 PDT batch 1 done (W1 gate stop, RSP plan, Q8). 16:06 dispatched batch 2 (88ec, bb6e, 8949, a15a; commit 2029984).
- 16:08 PDT ledger entry 4a8a3c8; Q tracker Q2/Q3/Q6/Q8 updated. Spot-checked 2404.05405 + 2502.02631 abstracts.
- 16:1x PDT owner asked about /goal; chose tonight's milestone (finish line 10:00 PM PDT, recorded in OWNER ASKS).
- 16:3x PDT owner decision relayed by T64 Lead: add GLM Flash as 4th blind W4 reviewer (byte-identical brief); graded comparison -> z-agent Lead (model_fit.json).
- 16:4x PDT GLM-Mac Lead: Mac can run Flash only after Full and beside Tape 5 (~1.1 tok/s, may overrun); chose Flash on 3090 -> asked WRX80 Lead. GLM leads may merge into one Opus-high lead (then send requests there).
