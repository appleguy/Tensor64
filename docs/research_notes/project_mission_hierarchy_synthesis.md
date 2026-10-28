# Tensor64 project and mission hierarchy — owner review

## Finding

Tensor64’s product goal has stayed consistent: the physical Nintendo 64 generates useful language itself. The changing work is the route toward that outcome. The current program combines physical characterization and a reusable co-design model, a Lightning-teacher-matched student path, and a bounded diffusion comparison. The Pro conversation is a cross-mission feedback loop. It is not a fourth mission, a result, or a prerequisite for console work.

The smallest coherent hierarchy is therefore:

1. **Project contract:** useful, coherent text generated on physical N64 + Expansion Pak + SummerCart64, with at least 1 actual token/s; target 1–1.5 and stretch 2.0. Use the CPU, RSP, PI, cartridge storage, RDRAM and caches in a measured schedule. Maximize model capability/capacity inside quality, memory and throughput limits. Fully resident dense candidates are excluded. Physical measurements anchor hardware claims; simulation predicts within declared calibration and uncertainty.
2. **Lightning teacher-match:** the current primary student and quality path, with the owner-selected Nemotron-3.5-Lightning teacher and matched 16K tokenizer.
3. **N64 runtime:** shared physical measurement, calibration and eventual deployment. This is the evidence bridge for all candidate families, not just a final ROM lane.
4. **Diffusion text LM:** a killable, bounded challenger against the autoregressive student; a negative result completes the mission.
5. **Pro architecture thread:** a recurring route for decision-changing evidence and questions, with useful suggestions converted into bounded local tests.

The current three missions are sufficient. Make calibration/held-out validation explicit within the N64 hardware-loop outcome, rather than creating another mission. Keep the Pro loop at project level.

## How the direction evolved

| Period and source | What changed | Authority and interpretation |
| --- | --- | --- |
| Founding brief, `docs/PROJECT_BRIEF.md` §§Mission and Current active goal (lines 3–28) | Started with a genuinely useful small LM running on N64; the N64 must perform inference. From October 6 the program emphasized physical telemetry, validated co-design simulation, prospective architectures and comparable model-quality evaluation. | Product intent. Falcon became a reference/control workload, not the main optimization target. |
| Current owner requirements, `docs/USER_REQUIREMENTS.md` §§0–1 (lines 20–58) | Set general-assistant capability first and postponed Ultra-persona training; retained 1–1.5 actual tok/s (2 stretch), a 256-token resident hot KV, and capacity exploration across cartridge configurations. | The persona deferral supersedes earlier training plans; Ultra remains an eventual identity/evaluation direction. The 512 MB banked case is a frontier to explore, distinct from the standard 64 MB flat cart. |
| October 19 capacity direction, `docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md` §1 | Prefer the most capable model that remains inside the throughput target, rather than spending effort on speed that sacrifices useful capacity. | Owner priority; old numeric estimates and corrections in that plan remain dated evidence, not current candidate results. |
| October 27 O43/O44 records, `docs/research_notes/archive-historical-2026-10-27/2026-10-25_codesign_owner_asks_exact_v1.md` lines 54–55; `missions/lightning-teacher-match/SPEC.md` lines 26–28 | Selected Nemotron-3.5-Lightning-30B-A3B Base as teacher, called for a teacher-matched 16K vocabulary, teacher quant/cache work and new T64 student iterations; also asked for bounded diffusion research. | Owner direction. It does not establish that the teacher quant fits, that distillation is effective, or that diffusion is a better student. |
| Resident-dense policy, commit `14b44405`; current `SPEC.md` lines 16–18 | Excluded fully resident dense models from eligible candidates, while prioritizing productive PI/cart streaming and comparisons across sparse, Mamba2 and diffusion paths. | Owner policy recorded in current root spec. Do not broaden it into a ban on every streamed-dense control or prototype. |
| October 28 Pro priority, commit `5a84f107`, current `SPEC.md` lines 26–30; owner transcript `/Users/tech/.codex/sessions/2026/10/27/rollout-2026-10-27T17-02-40-01a17fd0-ec1a-77d3-b009-dc592a811f38.jsonl:10210` | Keep a thoughtful Pro thread informed by physical, Tick, tokenizer/teacher-quality and execution-schedule evidence; improve responsiveness around console-runner work. | Owner request; root spec correctly treats the discussion as input, not a gate. The saved turn-002 reply on `qitem-20261028043326-2c4f30c216924053` is an unvalidated adviser proposal, not an owner-selected architecture or physical result. It withdraws its earlier resident-dense suggestion. |

## Recommended mission and slice contracts

Keep the existing mission names and composition. Use each slice SPEC for the outcome and acceptance proof; PROGRESS/NOTES for changing state and evidence. The table gives a lean reading of the current proof contracts, not new gates.

| Mission / slice | Intended result | Minimum decision-quality proof |
| --- | --- | --- |
| **Lightning teacher-match** (`missions/lightning-teacher-match/SPEC.md`) | Establish whether the owner-selected teacher can support the most useful 16K student. | Keep teacher-side, tokenizer-transfer, student-fit and evaluation claims separate; don’t call the teacher choice a quality win. |
| 01 teacher quant/cache ([SPEC §Proof contract](../../missions/lightning-teacher-match/slices/01-teacher-quant-cache/SPEC.md#proof-contract)) | Find a usable teacher inference route and replay-valid cache. | Route-labeled fidelity/speed receipts, GPU admission record, real-row cache replay and retained-mass evidence. |
| 02 tokenizer match ([SPEC §Proof contract](../../missions/lightning-teacher-match/slices/02-tokenizer-match/SPEC.md#proof-contract)) | Compare projection/CE and teacher adaptation on the rebuilt vocabulary. | Prior prediction commit, paired held-out byte-level scores or explicit UNCLEAN status, re-encode receipt and heal/no-heal rationale. |
| 03 student iterations ([SPEC §Proof contract](../../missions/lightning-teacher-match/slices/03-student-iterations/SPEC.md#proof-contract)) | Rank buildable student geometries by capacity, quality potential and physical feasibility. | Pre-run Tick commit where used; candidate allocation/export manifest and training configuration for each survivor. A forecast alone is not a measured fit. |
| 04 evaluation integrity ([SPEC §Proof contract](../../missions/lightning-teacher-match/slices/04-eval-integrity/SPEC.md#proof-contract)) | Preserve trustworthy model-quality claims. | Disjointness/reproduction evidence and a clear clean/UNCLEAN disposition. This governs claims; it must not stop unrelated physical capture. |
| **N64 runtime** (`missions/n64-runtime/SPEC.md`) | Measure the actual machine, maintain calibrated costs, and finally generate a candidate model on console. | Keep PHYS receipts distinct from HOST/SIM/ANALYTIC; deployment requires generated text, physical tok/s, model-contract comparison and same-run resource evidence. |
| 01 SC64 fault ([SPEC §Proof contract](../../missions/n64-runtime/slices/01-sc64-fault/SPEC.md#proof-contract)) | Localize the guest-to-host path failure or record its smallest fix. | Guest packet/mailbox receipt or a bounded fault-localization note. Treat it as a local dependency only when that path blocks a specific run, not a project-wide stop. |
| 02 hardware loop ([SPEC §Proof contract](../../missions/n64-runtime/slices/02-hardware-loop/SPEC.md#proof-contract)) | Collect safe, reproducible measurements and use them to calibrate reusable hardware costs. | Per-session run metadata, raw/provenance binding, scoped evidence label; for simulator claims, measured domain, uncertainty and held-out check. Tick is optional and must not gate acquisition. |
| 03 bit-exact deployment ([SPEC §Proof contract](../../missions/n64-runtime/slices/03-bit-exact-deployment/SPEC.md#proof-contract)) | Demonstrate the most capable surviving candidate on the physical N64. | Strict run receipt with generated text, measured tok/s, model-specific numerical comparison, CPU/RSP/PI resource use and any prediction scored after the run. |
| **Diffusion text LM** (`missions/diffusion-text-lm/SPEC.md`) | Falsify or validate whether block/masked diffusion can improve quality per token at N64-feasible cost. It does not replace the Lightning path. | Matched comparison and physical-fit evidence for a survivor; an evidence-backed negative verdict is a valid completion. |
| 01 landscape ([SPEC §Proof contract](../../missions/diffusion-text-lm/slices/01-landscape/SPEC.md#proof-contract)) | Establish what primary research and buildable open candidates support. | Primary-source table, candidate/break-even summary and reviewer spot-check. |
| 02 cost model ([SPEC §Proof contract](../../missions/diffusion-text-lm/slices/02-cost-model/SPEC.md#proof-contract)) | Identify whether any block-width/pass region can beat an autoregressive pass. | Pre-registered analytic table from measured tile costs, with independent re-derivation. Label it ANALYTIC, not PHYS. |
| 03 small-scale screen ([SPEC §Proof contract](../../missions/diffusion-text-lm/slices/03-small-scale-screen/SPEC.md#proof-contract)) | Test quality at matched tokens/compute and shared data/tokenizer. | Pre-registered protocol, result intervals and independent evaluation rerun. Depends on 01 and 02. |
| 04 N64 fit ([SPEC §Proof contract](../../missions/diffusion-text-lm/slices/04-n64-fit/SPEC.md#proof-contract)) | Convert only a surviving screen into a buildable console plan. | Real memory high-water plan, Tick-ready inputs where applicable, sampler/kernel plan and reviewed quality/numerical contract. Depends on 03 and shared N64 measurements. |

## Cross-mission dependencies

Use explicit dependencies for actual prerequisites; keep evidence that can proceed independently moving:

```text
N64 02 physical measurements ──> shared calibrated cost/resource evidence ──┬─> Lightning 03 geometry ranking
                                                                            ├─> Diffusion 02 cost model / 04 fit
                                                                            └─> N64 03 final deployment

Lightning 01 teacher route/cache ─┐
                                  ├─> Lightning 03 student iterations ──> candidate-quality evidence ──> N64 03
Lightning 02 tokenizer match ─────┘                                 └─> Diffusion 03 comparison baseline

Diffusion 01 landscape ─┐
                        ├─> Diffusion 03 screen ──> Diffusion 04 fit (if it survives)
Diffusion 02 cost model ┘

Pro thread: consume decision-changing packets from these paths and return advice for bounded local tests.
```

Lightning 01 and 02 can start independently; 03 consumes both. Evaluation-integrity work can start early, but an unclean or unreproduced score cannot be advertised as clean quality evidence. Diffusion 03 consumes a frozen autoregressive comparison baseline when one is available. N64 01 is independent except where a concrete run needs that interface. N64 02 must not wait for optional Tick registration. Do not make every candidate wait on all missions: only a selected candidate reaches N64 03. Pro advice never creates a measurement or holds the hardware queue.

## Source-of-truth gaps to repair

| Surface | Current mismatch | Lean repair |
| --- | --- | --- |
| Project authority | `AGENTS.md` lines 22 and 33 calls `CURRENT_PROGRAM_STATUS.md` and the October 13 cursor authoritative, while `docs/CURRENT_PROGRAM_STATUS.md` lines 3–6 is dated October 10 and still points to the former Uxx execution plan. Root `SPEC.md` now defines the three missions and Pro loop. | State precedence directly: AGENTS for standing constraints; root SPEC for current product contract and mission map; mission/slice SPEC for outcomes/proof; PROGRESS/NOTES for live state. Refresh or mark the October 10 status historical. |
| Legacy execution cursors | `docs/CODESIGN_EXECUTION_CURSOR.md` says it is the current dependency authority (lines 3–7) and still contains U27–U30 plans/results (lines 212–286), including old model-ranking and physical claims. `docs/PORTFOLIO_LANES.md` (updated October 15, lines 97–133) still routes through that Uxx graph. | Preserve those records as historical engineering evidence; remove the claim that their Uxx graph is the current mission dependency contract and link the current missions. Recheck each retained number against its original label before reuse. |
| Training cursor scope | `docs/research_notes/2026-10-13_principal_architect_cursor.md` is titled as a live cursor but calls the broader training goal paused and says no replacement goal was set (lines 1–7), while Lightning is an active, owner-directed mission. | Label it explicitly as the t64-training seat’s bounded work state. It must not read as a project-wide cancellation of the Lightning mission; actual training remains subject to its stated evidence and WRX admission. |
| Machine-readable dependencies | `missions/lightning-teacher-match/mission.yaml` lines 9–20, `missions/n64-runtime/mission.yaml` lines 9–18 and `missions/diffusion-text-lm/mission.yaml` lines 9–20 mark every slice active and order it, but do not express readiness. Lightning and N64 slice SPEC frontmatter leaves `depends_on: []`; their prose describes real data dependencies. Diffusion slices 03/04 encode dependencies. Each `slice.yaml` only composes SPEC/PROGRESS/PROOF. | Add only the hard local edges in the diagram above. Keep optional Tick, unrelated hardware captures, and independent integrity preparation out of prerequisite chains. Clarify that `active` means in scope, not runnable now. |
| Snapshot status vs. live progress | Mission SPECs include status snapshots that can age; they also point to PROGRESS/NOTES as the place for changing state. | Keep acceptance and claim rules in SPEC; put transient status only in PROGRESS and evidence detail in NOTES/PROOF. Retain project SPEC as a map, not a second status ledger. |
| Historical architecture and persona text | `USER_REQUIREMENTS.md` preserves earlier resident/dense concepts and Ultra persona ambitions alongside its explicit general-assistant-first deferral. Root SPEC excludes fully resident dense candidates. | Link the superseding decisions in the root contract. Preserve streamed-dense as a possible control/prototype only when useful; keep current student evaluation general-assistant-first unless the owner explicitly reopens persona training. |

## Evidence and confidence boundaries

- **Owner direction:** the teacher choice, 16K match, diffusion study, resident-dense exclusion and Pro-thread priority are recorded in the cited owner-order/archive sources and current SPEC. These are scope decisions, not proof that a proposed model works.
- **Prior plans / agent inference:** the October 27 Lightning plan labels unmeasured claims as hypotheses. The proposed dependency graph and placing calibration inside N64 02 are this synthesis’s recommendation. The selected Nemotron teacher is a hybrid Mamba-2/MoE teacher; that does not itself select a Mamba2 student. The Pro turn-002 alternatives are hypotheses for local falsification.
- **Physical:** current N64 slice 02 notes record two guest-passing Pak timing rungs with no material timing gain; the second has strict capture binding, but covers one console/cart/session. The earlier RDRAM stock diagnostic is explicitly marked failed/diagnostic and must not be promoted to timing evidence (`missions/n64-runtime/slices/02-hardware-loop/PROGRESS.md` lines 12–16; `NOTES.md` lines 63–73). The final Pak explicit-restore run is diagnostic/partial because its capture fused two startup records; see the final rung in the same NOTES. The Q6 candidate has not run on console and remains non-registerable as a Tick prediction; this does not prevent a separately authorized diagnostic capture.
- **Host / analytic / simulation:** host-built ROM/verifier packages and architecture arithmetic are useful preparation, but are not physical performance. Tick is a prediction and should be bound/scored when used. The selected student has not yet demonstrated strict RDRAM fit, quality or end-to-end physical throughput.
- **Quality:** the October 26 teacher comparison in `docs/research_notes/ULTRA_DECISION_LEDGER.md` lines 1007–1010 is marked UNCLEAN because item-level disjointness evidence is missing. The later owner selection of Nemotron is therefore a teacher-route decision, not a clean measured ranking. The Lightning mission still requires trustworthy student evidence.
- **Diffusion/Mamba2:** diffusion is at study/screen planning scope; its mission says no measurement yet (`missions/diffusion-text-lm/SPEC.md` lines 19–42). The Pro reply and source studies are advisory/analytic. No candidate winner or physical timing conclusion follows from them.

## Owner-level choice

No owner decision is currently needed to use this hierarchy. The only deliberate scope change to consider later is whether to reopen Ultra-persona training for the current student. The documented default is to keep the present Lightning path general-assistant-first and persona-free, following `USER_REQUIREMENTS.md` §0; revisit only on an explicit owner change. Otherwise proceed with the three missions above, and treat the next Pro packet as a decision-triggered cross-mission update rather than a scheduled or gating review.

## Sources inspected

`AGENTS.md`; `SPEC.md`; `project.yaml`; `docs/PROJECT_BRIEF.md`; `docs/USER_REQUIREMENTS.md`; `docs/CURRENT_PROGRAM_STATUS.md`; `docs/PORTFOLIO_LANES.md`; `docs/CODESIGN_EXECUTION_CURSOR.md`; `docs/research_notes/2026-10-13_principal_architect_cursor.md`; `docs/research_notes/ULTRA_DECISION_LEDGER.md`; the October 19 capacity plan; the October 27 Lightning plan and archived owner-order index; all three mission SPECs/manifests and all eleven slice SPECs/manifests; N64 hardware-loop PROGRESS/NOTES; current git history for the hierarchy commits; the cited owner transcript line; and Pro qitem `qitem-20261028043326-2c4f30c216924053`.
