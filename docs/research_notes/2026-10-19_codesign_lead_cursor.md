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

## STATE
- 15:45 PDT: launched; read charter, plan, W0 budget sheet, ledger 14:38/14:46/15:43.

## LOG (append)
- 15:45 PDT cursor created.
