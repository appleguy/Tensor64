# T64 Co-design Lead cursor (Pacific time)

Herdr name `t64-codesign`; title "T64 Co-design Lead: model research + N64 co-design"; Claude Code Opus 5.5 xhigh.
Charter: `2026-10-19_codesign_lead_charter_v1.md` (owner's verbatim words). Tracker: `2026-10-19_capacity_maximization_plan_v1.md`
(Q tracker Q1-Q8 + W1/W2/W4 are mine). Decisions: `ULTRA_DECISION_LEDGER.md` (append, dated, PDT).

## GOAL BLOCK (from charter 2026-10-19 ~15:50; edited only by the z-agent/T64 Lead on priority change, lane completion or weekly review)
- **Outcome:** answer the owner's capacity question with evidence: the largest, most capable N64-native model inside 1.0-1.5 tok/s
  (667-1000 ms/token), using CPU, RSP, RDRAM, PI, SC64 SDRAM (64 MiB) and SD (512 MB) as fully as is valuable.
- **Evidence:** a Pareto table of params vs ms/token at 1.0 and 1.5 tok/s with the candidates picked for GPU proxy training; a held-out
  physical residual <= 10% for each chosen family; the blind reviews (GLM Full, Sol 6.1 xhigh, ONE scoped Cloud Fable 5) merged and graded
  in the ledger; a primary-source spot-check of the hardware assumptions; an architecture pick backed by these that lifts the training gate.
- **Constraints:** label every number MEASURED-PHYS / SIM / ANALYTIC with a path; freeze predictions before physical runs; console via
  `z-agent-tensor64-hil` (HIL lock, strict verifier), ask owner (selector) for reset/AUX; Fable = one paid run only, record cost;
  not mine: queue/lanes, evals of running arms, IF/SFT/DPO, data (T64 Lead / Data Lead).
- **Model/budget:** Opus xhigh for me; bounded coding/research to Codex gpt-6-luna xhigh via `zd send --new codex`; one background
  `zd wait` per batch; review every diff. Self-clear at ~250-300k context.
- **Review trigger:** architecture pick landed, owner priority change, or the weekly fleet review.
- **Framing (owner 2026-10-19):** outcome and proof, not wall-clock dates or named milestones (the ~2026-10-21 target date was dropped); reworded by the z-agent Lead 17:0x PDT, same outcome.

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
| 16:48 10-19 (/goal) | "Advance the capacity study as far as the evidence allows: W1 Pareto committed with 3-5 candidates picked, W5 proxy specs agreed with the T64 Lead, and the W4 review brief frozen (commit + sha256) and sent to GLM Full, Sol 6.1 xhigh and the one scoped Fable run; ledger and Q tracker current. Stop when these hold or you are blocked on the owner or hardware. (Owner 10-19: chose this milestone; no wall-clock deadline.)" | this row; supersedes the 22:00 finish line | OPEN (Flash stays a non-blocking 4th reviewer per the ~16:25 selector) |

## HANDOFF (16:55 PDT 2026-10-19, O-046 self-clear at ~252k) - READ FIRST AFTER THE GOAL BLOCK + OWNER ASKS
Owner /goal (selector 16:1x): by 22:00 PDT tonight: W1 Pareto reviewed + 3-5 candidates picked; W5 proxy specs sent to T64 Lead for the
post-L256 chain; W4 brief frozen (commit+sha256) and sent to GLM Full, GLM Flash, Sol 6.1 xhigh and ONE Fable run; ledger + Q tracker updated.

DONE so far: W0/W3a/W3b/W5 inputs read; Luna batch 1 (W1 v1 gate stop + MoE history in `/Volumes/NVM/AI Agent Runtime/state/zd/20261019-154939-1f93/baseline_gate.md`;
RSP/CPU ceiling plan `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` approved with split; Q8 `2026-10-19_capacity_prior_art_gaps_v1.md` graded);
batch 2: W1 v2 DONE e1c174b (`codesign/tools/capacity_candidates_v1.py` + tests, `codesign/results/e2e-stage-primitives-sol5-v1/`,
`codesign/results/capacity-candidates-v1/predictions.json` (results[589]; each has compute.ms_per_token, resource_ms, amdahl_shares; top-level
pareto_1000_ids / pareto_667_ids), report `2026-10-19_capacity_candidates_pareto_v1.md`). Ledger entries 16:08 (4a8a3c8) and 16:50 (493e5f9).
Key W1 results: SOL5 recal -0.076%; L257 as trained 653-661 ms + RDRAM ~9.0-9.3 MB > 7.6 MB (NOT feasible; corrected to T64 Lead 16:5x,
they logged ad32836); spec batch-k only wins at acceptance >= ~0.9; INT2 dominates frontier but on frozen 145 [80,230] MMAC/s; 1x Engram
leaves ~17 MB SDRAM = 13.6 INT4 one-expert/layer banks, 1.5x leaves none; SD topic bank 313M unique @535.6 ms, 757 ms/switch.

NEXT (in order):
1. Review the W1 v2 CODE diff (e1c174b) for the RDRAM formula, stream fit, MoE router/top-k terms (I read only the report). Query
   predictions.json for the INT4-only, RDRAM-feasible frontier (do not rely on INT2 rows until ROM 1a measures INT2).
2. Pick 3-5 candidates + matched control (L255 recipe). Preliminary leaning (decide with the INT4 table): C1 resident width that fits
   (FFN 1536, or FFN 2048 + head_rank factorized head); C2 MoE ON TOP OF 1x Engram (top-1, prev_token route, 8-16 experts x 512, INT4)
   since Engram >> MoE > dense at 1B (T64 Lead 16:35); C3 streamed ping-pong cores (core_resident=False, n_groups=2); C4 per-loop low-rank
   deltas or PLE only if cheap trainer work (needs-trainer-work); INT2 after ROM 1a. Write W5 proxy specs (50M + 200M tokens per W5
   `2026-10-19_experiment_compute_audit_v1.md`; configs 1:1 T64CSConfig; same data/tokenizer/eval as L255) and SEND TO T64 LEAD BEFORE
   ~19:30 (first chain after L256 ~20:15; 500-job cap; they said ask before ~20:00).
3. Workers blocked/finished:
   - ROM 1a bb6e (74c077b, receipt `2026-10-19_probe_rom1a_build_receipt_v1.md`): BLOCKED on toolchain path - my task's "nothing under ~"
     was too strict. New task: read-only use of the existing libdragon toolchain under ~ is allowed (no writes there), and ADD the
     signed INT2 case (frontier depends on it). Re-dispatch via zd send --new codex (gpt-6-luna xhigh).
   - ROM 2 8949 BUILT (1ef8e24, receipt `2026-10-19_probe_rom2_build_receipt_v1.md`, `benchmarks/n64/probe_rom2/`): review, then physical run
     under HIL lock (skill z-agent-tensor64-hil; `scripts/sc64_lock.py`; strict verifier). Ask owner by selector for reset/AUX only if
     needed (Q7) and record the answer.
   - Spec-decode a15a BLOCKED (needs L255 checkpoint on Mac). Low priority now (break-even p>=0.9). Either give it the checkpoint path
     (find via ledger/queue spec wave27 l255) for a cheap prompt-lookup-only replay, or close it and log why.
4. W4: fill `2026-10-19_w4_capacity_review_brief_v1.md` fixed facts (W0 numbers with labels, MoE 1B scores, L257/L258 results +
   RDRAM correction, W1 Pareto summary, C1-C5 definitions, proxy ladder). Freeze: request JSON with ONLY the System + User sections
   (format of `2026-10-19_glm_full_if_core_request_v1.json`: model mac-colibri-glm53-full, max_tokens 24576, enable_thinking, reasoning
   high, temp 1.0, top_p .95), commit + sha256, byte-identical to all 4 reviewers. Send: GLM-Mac Lead (Full on Mac, slot tentative
   19:30-23:00; tell them preference "Full on Mac, Flash on 3090"); Flash: WRX80 Lead asked 16:4x for the 3090 after L258 (~19:30) - no
   answer yet (Remote Control route; if silent, ask GLM-WRX80 Lead; Mac Flash after 23:00 only with owner selector via GLM-Mac Lead);
   Sol: `zd send --new codex --model gpt-6.1-sol --effort xhigh` with the brief + "write answer to docs/research_notes/2026-10-19_w4_review_sol_v1.md";
   Fable: ONE Agent call (model fable, isolation remote) with the frozen text; record cost in ledger. GLM leads may merge into one lead.
5. After reviews land: grade per question (points only it found / wrong claims / acted on) in ledger; Flash-vs-Full comparison to the
   z-agent Lead for ops/fleet/model_fit.json; predictions scored when proxies land.
6. Keep the capacity-plan Q tracker current (Q1-Q8 rows; Q1 gets the candidate pick; Q7 when console needed).

Facts for picks (kept):
- MoE scored (T64 Lead ledger 16:35 e02fc3a; same corpus refined_v2, 1.0B tok, seed 1996, d512, 3 layers; fixed val n1024 general NLL):
  L150 Engram fullhead 4 loops 78.5M 3.1695 | L110 Engram 79.6M 3.2858 | L130 MoE 16x top-1 current-route (expert 320 + shared 1024,
  4 loops, 35.7M) 3.4215 | L120 MoE prev-token route 3.4338 | L100 dense 12.0M 8 loops 3.4598 | L140 dense randdepth 3.4944. MC600
  acc_norm: L150 .277, L130 .257, L120 .248 (chance ~.245). => MoE > dense by .03-.04 (not compute-matched); Engram > MoE by .14-.26;
  prev-token (prefetchable) routing costs only ~.012 vs at-layer routing. Family (c) live only as MoE ON TOP OF Engram (needs proxy).
  Caveat: L120/L130 reasoning-slice NLL identical 3.1724 (check before use). Raw T:\z-scratch\t64q1\direct\moe_L120_L130_score\*.json.
- Trainer T64CSConfig expresses: MoE (num_experts, expert_ffn_hidden, top_k, route_mode per_layer, moe_route_source prev_token/early_layer),
  ping-pong cores (core_resident=False, n_groups), loops_per_group, engram_v2, head_rank. NOT: per-layer embeddings, INT2 QAT, per-loop LoRA,
  token-hash routing, SD topic banks.
- Peers: T64 Lead (SendMessage "T64 Lead: research, co-design, training queue"); GLM-Mac Lead; WRX80 Lead (Remote Control); Luna panes via
  zd (session codex). Messages start "[peer t64-codesign via herdr; not the owner]", batched, "no reply needed".

## LOG (append)
- 15:45 PDT cursor created.
- 15:49 PDT dispatched 3 Luna xhigh tasks (commit 1293541); 15:5x GLM-Mac Lead request -> tentative slot 19:30-23:00.
- 16:0x PDT W4 brief questions drafted.
- 16:04 PDT batch 1 done (W1 gate stop, RSP plan, Q8). 16:06 dispatched batch 2 (88ec, bb6e, 8949, a15a; commit 2029984).
- 16:08 PDT ledger entry 4a8a3c8; Q tracker Q2/Q3/Q6/Q8 updated. Spot-checked 2404.05405 + 2502.02631 abstracts.
- 16:1x PDT owner asked about /goal; chose tonight's milestone (finish line 10:00 PM PDT, recorded in OWNER ASKS).
- 16:3x PDT owner decision relayed by T64 Lead: add GLM Flash as 4th blind W4 reviewer (byte-identical brief); graded comparison -> z-agent Lead (model_fit.json).
- 16:4x PDT GLM-Mac Lead: Mac can run Flash only after Full and beside Tape 5 (~1.1 tok/s, may overrun); chose Flash on 3090 -> asked WRX80 Lead. GLM leads may merge into one Opus-high lead (then send requests there).
- 16:34 W1 v2 done; 16:2x ROM 2 built; ROM 1a + spec-decode blocked (see HANDOFF). 16:5x L257 correction sent + ledger 493e5f9. 16:55 handoff written for O-046 self-clear.
- 16:36 PDT (machine clock; earlier "16:5x" labels in this cursor ran ~20 min fast) restart after O-046 self-clear. Reviewed W1 v2 code e1c174b:
  (1) MoE expert compute charged at pure MAC rate; measured stream bank costs ~2.18x pure MAC -> MoE rows ~90 ms optimistic;
  (2) prefetched held experts need 2x RDRAM (or a 3-slot reuse schedule); (3) LoRA/PLE also pure-MAC (lower bounds); (4) negative
  per-transfer setup fit (-0.146 ms). (5) Missing family: Engram on SD (8 random reads/token = +6.5-7.6 ms MEASURED-PHYS,
  2026-10-17_sd_measured_v1.md; SD reads serialize with PI DMA) -> W0/Q4 "SD not viable per-token" is too pessimistic at H=8.
- 16:41 dispatched Luna 7c39 (W1 v2.1: fixes + families A-E, task v3 8e30271 + addendum) and ca61 (ROM 1a v2: toolchain read-only
  at ~/.local/share/n64-toolchain like ROM 2, + signed INT2 case). Spec-decode a15a CLOSED (break-even only at acceptance >= 0.9;
  not worth the L255 checkpoint copy now). ROM 2 reviewed (Ares smoke incomplete; two z64 files, receipt hash = build/ one);
  runner scripts/run_probe_rom2_physical.py 676025a; physical run started 16:42 under sc64_session (900 s limit).
- 16:47 W5 draft e2c1429: `experiments/t64_quality/w5_codesign_proxy_ladder_v1.json` (X0 ctrl, X1/X2 Engram 4x/12x SD, X3/X4 MoE
  8/32 x512 compute-matched prev_token, X5 ping-pong 2x2, X6 FFN 1344; 50M+200M), predictions frozen in
  `2026-10-19_w5_codesign_proxy_specs_v1.md`. SIM fit column waits for 7c39. W4 brief fixed facts + C1-C5 inserted (Pareto placeholder).
