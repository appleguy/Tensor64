# Tensor64 critical path to useful physical generation at ≥1 token/s

Audit for [SCO-157](/SCO/issues/SCO-157), evidence frozen **2026-10-29 09:16:21Z**. **HOST read-only analysis; no independent review.** Evidence includes two new Lead-run Q6 captures at **09:04Z and 09:06Z**, discovered during this audit. Recommendations and effort/risk estimates are **JUDGMENT**, not measurements. The companion [candidate-tasks](/SCO/issues/SCO-157#document-candidate-tasks) contains eight dispatchable descriptions; none was dispatched by this audit.

The project has substantial physical component evidence and synthetic decoder evidence near the target. It has **not demonstrated one trained, useful candidate with the required context, complete memory/storage layout, exact deployed arithmetic, and sustained physical output rate together**. The critical path now runs through that combination. More kernel correctness, a fit screen, or a teacher result alone cannot close it.

## Evidence boundary and current corrections

`R` below means `/Volumes/NVM/AI_Coding_Projects/Tensor64`; `W` means `/Volumes/NVM/Paperclip/workspaces/tensor64`. Canonical source was inspected from `74b0fd3a` through **`9f3c457ccbe13f848526c6e1fa6da25fbe97592e`**; other writers advanced HEAD during the audit. The final hash snapshot had 66 dirty/untracked entries. No canonical source was edited, staged, cleaned, or committed. Only this task's `W/sco157_audit/` was written, following the restored live task description. Sources are pinned by SHA-256 in `evidence-manifest.json`, rather than assuming that a shared checkout is immutable.

Labels: **PHYS** = an actual console observation, with acceptance limitations stated; **HOST** = source inspection, CPU/GPU work or offline analysis; **SIM** = simulator output; **ANALYTIC** = arithmetic under named assumptions; **JUDGMENT** = a recommendation or subjective risk. Historical seconds from Count retain their source's conversion; this audit does not upgrade them to externally calibrated time. No new emulator, simulator, GPU, training, teacher-scoring, or console run occurred here.

| Conflicting statements | Finding and evidence that takes precedence |
|---|---|
| Older hardware-loop text says the VU-spacing Q6 ROM never ran. | **PHYS diagnostic:** ROM `6fe15c72…` ran on 2026-10-28 21:05Z and failed. Raw SHA `46a27b33…` rehashed here; commit `74b0fd3a` records its failure. Its 128 SAMPLE lines versus `DONE samples=104` must remain visible. |
| The initial Q6 result at `74b0fd3a` and [SCO-131](/SCO/issues/SCO-131) host report say the activation-address fix has no post-fix execution. | Correct at authorship, superseded by the **09:04Z/09:06Z PHYS diagnostics** below. Commit `41c48abe` now records both confirmations; the older host outcome remains historical. Do not commission duplicate correctness captures from its stale next-action sentence. |
| The ledger and early [SCO-133](/SCO/issues/SCO-133#document-report) call Arch A Engram-off because `use_engram=false`. | **HOST source:** `t64cs_hybrid.py:108–110,407–411` independently enables `engram_v2` and requires the legacy flag false. The draft supplies v2. The flag is not an Engram-v2 absence defect. This correction does not supply missing projection placement, exporter bytes, or a fit proof. |
| The multi-position desk study says no acceptance result was located. | **HOST:** `2026-10-27_spec_decode_acceptance_replay_host_v1.md` records a Dory-4B prompt-lookup replay. Its best reported sequence progress is 1.276 target tokens/verify step. It is neither student MTP acceptance nor console speed. |
| Mission progress, `W/RESULT.md`, and historical reports retain training holds and say diffusion is parked. | Current owner direction, `SPEC.md` (`a1b974e0`) and workspace instructions win: training/distillation authorized under fresh resource admission; Mamba2/diffusion research open. Keep **UNCLEAN** residuals and the lockbox exclusion. No independent-acceptance gate is added. |
| A 6,431,136 B vocabulary what-if appears to fit, while the champion matrix does not. | Different graphs. The former is a dense proxy, not the MoE/Engram candidate. The corrected 2×2×2 additive matrix is the applicable **ANALYTIC scenario**, still not a linked candidate. |
| “512 MB banked cartridge” suggests directly addressable SC64 SDRAM. | **HOST primary-source inspection:** pinned SC64 `a1e7996…`, `docs/01_memory_map.md` and `fw/rtl/n64/n64_pi.sv:241–262` describe a fixed 64 MiB SDRAM window plus separately configured flash. No upstream ROM-SDRAM bank switch was found. Larger assets require an explicit storage/paging design; SD backing capacity is not PI-addressable residency. |
| Old SD report says overlap is physically impossible; a later short probe says it is free. | Both overgeneralize. **PHYS:** the 10-21 BRAM probe overlaps SD with 64 KiB PI chunks; the full-layer BRAM experiment instead increases recorded wall time from 951.07 to 1,658.66 ms/token and fails its strict trace pairing. Transfer size, destination and API ordering matter. |
| Stock PI is 5.267 MB/s, whereas geometry PI is ~14.79 MB/s despite the same boot tuple. | **HOST source plus PHYS notes:** geometry `pi_set_production()` explicitly sets `5/5/15/1`, then restores boot; the stock probe uses boot `64/18/7/3`. Boot readback is not the timed transaction setting. |

### New Q6 result, bounded precisely

The Lead's new `q6-root-cause-sco131-hostonly-v1/lead-runner/` contains a completed receipt, matched uploaded/readback ROM **`f901620c754bfc8bdd55a29bc746e0eae6c45c43aef50dbdd9bb4ae5598a8cdc`**, and 12,418 raw bytes with SHA **`b2a0ce642bc832977b6e85cfb75cba9ca1bbe349ee9241faf821eb710cd6c200`**. The second boot, `lead-runner-boot2/`, has 12,418 bytes with SHA **`bbd67dd7853e4719e67ea9c2d9b04f32c4d87e80975c5bde24c7b62f761eea51`**. This audit rehashed both and parsed **256 samples total**: every error field is zero, every output hash matches the committed oracle/zero table, and the cross-boot sample hash maps are identical. Boot 1 also has zero unstable fixture/M/schedule hash groups and zero A/S disagreements across 16 fixture/M pairs; oracle equality establishes the same for boot 2. Both guests emit `DONE,ok=1,samples=128,mailbox=1`. The saved parsers report oracle and serial-production checks passing. The Lead receipt records matching ROM readbacks and park restoration; this audit does not perform those device operations.

**HOST aggregation of PHYS diagnostic data:** boot-1 unrounded statistical medians in raw Count ticks are:

| M | A shared schedule | S serial schedule | N control |
|---:|---:|---:|---:|
| 1 | 12,474 | 12,226 | 1,931 |
| 2 | 20,859.5 | 22,422 | 2,004 |
| 4 | 38,007.5 | 42,740 | 2,087.5 |
| 8 | 72,560 | 83,519.5 | 2,331.5 |

The timer is first RSPQ write through wait after output DMA, for a **32×512 tile**, eight commands/sample. These are diagnostic raw windows, not token times or calibrated kernel service coefficients. The saved parser expressly is not the slice-02 receipt/Tick verifier; the receipt still says `NOT_REGISTERABLE`. Full strict acceptance and disjoint calibration are unresolved. This supports the sampled numerical correction; it does not prove whole-model exactness or end-to-end rate. Source-boundary correction: the Lead receipt prose says input/output transfers are excluded, but `main_q6.c:239–245` and the frozen candidate contract put group work and the final output-plane SP-DMA drains inside the waited/timed submission. Fixture/cache preparation and host upload/readback are outside. Use the executable boundary rather than the contradictory exclusion phrase.

The earlier trace remains **PHYS diagnostic, acquisition unaccepted** because its original teardown gate failed. Its 738,086 bytes rehash to `ec9f00a4…`. Host reconstruction and linked-address tests establish the missing `MP_ACT=0x220` base; later park restoration does not retroactively accept that old receipt.

## Dependency graph and edge evidence

```mermaid
flowchart TD
  A[Useful trained student and frozen evaluation contract] -->|E1 HOST partial| B[One checkpoint-tokenizer-export numerical ABI]
  B -->|E2 ANALYTIC incomplete| C[256 hot-KV strict live-memory layout]
  B -->|E3 HOST / ANALYTIC partial| D[Deployable cartridge and SD asset map]
  B -->|E4 HOST partial| H[Exact incremental generation and commit / rollback]
  K[Q6 tile correctness: new PHYS diagnostic pass] -->|E5 PHYS to calibration gap| F[Full candidate execution schedule]
  C -->|E6 ANALYTIC to execution gap| F
  D -->|E7 PHYS components only| F
  H -->|E8 HOST missing target trace| F
  F -->|E9 SIM / PHYS stand-ins only| I[One integrated physical candidate run]
  A -->|E10 HOST quality bound to identical artifact| G[Useful text at >=1 committed token/s]
  H -->|E11 HOST exactness to PHYS| I
  I -->|E12 PHYS not yet demonstrated| G
  X[Mamba2 / diffusion research] -->|E13 ANALYTIC / HOST research| B
```

| Edge | Required evidence and present state |
|---|---|
| E1 | **HOST partial:** teacher/tokenizer packages, Global-mass tokenizer pin, CE preparation and KD glue exist. The student progress records one QAT training step, not a useful trained Lightning/LFM student result. [SCO-139](/SCO/issues/SCO-139), [SCO-140](/SCO/issues/SCO-140), [SCO-144](/SCO/issues/SCO-144) continue this branch. Missing: quality and generation evidence bound to the deployed checkpoint. |
| E2 | **ANALYTIC:** champion matrix and `W/strict_rdram_candidates.json`. Eight of eight scenario totals exceed 7,597,480 B before unresolved live allocations. [SCO-133](/SCO/issues/SCO-133) owns the exporter/map work; no complete candidate lifetime/map proof was found. |
| E3 | **HOST source / ANALYTIC:** rank-128 head, row-packed input, Engram-v2 table and cartridge backing are separately enumerated in plan §6c. No complete runtime-read/write interval map of the trained export was found. Fixed SC64 mapping, save/debug/64DD regions must be included. |
| E4 | **HOST partial:** `e2e_decoder_v1/parity_vs_torch_v1.py` is real prior work, but has a fixed three-block dense path. Current full-model Q0.15 checks record 3/1,110 changed route assignments and max dynamic-route logit difference 0.49472 versus ~0.01018 with fixed reference routes. Neither is current-candidate incremental parity. |
| E5 | **PHYS diagnostic:** the new Q6 run passes sampled numerical checks above. `q6_multiposition_event_plan_v1.json` still lacks production-bound CPU/RSPQ/SP-DMA/overlap durations and disjoint held-out support. A calibrated service model is not established by these aggregate ticks. |
| E6 | **ANALYTIC gap:** single expert staging trades 495,360 B against buffering/overlap in the scenario. A fit-only substitution must preserve every live DMA consumer, routed value and speculative state; no concurrent lifetime proof accompanies this byte subtraction. |
| E7 | **PHYS components:** accepted PI/SP/RDRAM curves; A2 routing; real Engram compute; short BRAM overlap. They belong to different shapes/settings. The 323-case transfer run is strict-pass but full-span store CRC was not checked; the 152-case geometry capture lacks an independently retained original park-branch proof. Neither is a whole-candidate contention envelope. |
| E8 | **HOST / ANALYTIC gap:** Dory prompt lookup has measured replay acceptance; Tick expert unions use an independent-uniform assumption if route IDs are absent. No joint target-student trace of acceptance, routes, reloads and committed outputs was located. |
| E9 | **SIM extrapolated / PHYS stand-ins:** Tick's R=2 MoE+SD8+rank-head loop screen is 947.242 ms/token, explicitly excluding the separate input-row event and CPU decode and lacking real target Engram timing. A2 synthetic routing/weights physically reached ~946–956 ms/token. Neither is the student. |
| E10 | **HOST not completed for deployed candidate:** teacher speed, public teacher PPL, a finite training step and a toy parity suite do not establish coherent tiny-model output. Preserve an aggregate quality screen and public generation fixtures for the same export used on N64. |
| E11 | **HOST toy only for speculation:** [SCO-23](/SCO/issues/SCO-23#document-host-proof) covers 24,025 exhaustive + 2,170 boundary verifier cases. It does not cover target KV, loop-shared state, early routes, Engram history, exported arithmetic or ring rollover. |
| E12 | **PHYS not started for this candidate:** the bit-exact-deployment slice is a placeholder with no result in PROGRESS. A legacy Q1 generative decoder exists with an 80-token context; claiming that no N64 decoder ever generated would be wrong. The current complete target has no corresponding acceptance capture. |
| E13 | **ANALYTIC / HOST research:** [SCO-142](/SCO/issues/SCO-142) and [SCO-143](/SCO/issues/SCO-143) are active alternatives, not physically deployed students. They must enter the same identity, memory, numerical, storage and generation contract with architecture-specific state. |

The exact candidate's final integration and sustained visible generation are **not started/evidenced** in the inspected slice, even though substantial predecessor implementations exist. The problem is missing scope-specific evidence, not an empty runtime repository.

## Bounds that should drive decisions

**ANALYTIC, independently recomputed from the declared matrix:** closest overall = 7,618,456 B, **20,976 B over strict**, at context 128/streamed head/single staging. Closest preserving 256 hot KV = 7,966,616 B, **369,136 B over strict**, before unresolved terms. The resident-head/double-staging 256 scenario is 9,551,768 B. Do not present the 128-context cell as meeting the goal or treat strict policy as physical capacity: the Expansion Pak capacity is 8,388,608 B.

The matrix uses a 348,160 B context increment. The draft footprint formula's bare INT8 KV increment is 327,680 B; these are not interchangeable accounting definitions. The older [SCO-23](/SCO/issues/SCO-23#document-host-proof) 1,310,720 B KV fixture assumes fp16, whereas the draft's shared-loop INT8 formula gives 655,360 B at 256 positions, before a complete deployed representation/metadata account. None is a fit certificate.

**ANALYTIC conditional PI service screen**, using the matrix's streamed-head **14,795,024 B/output at M=1**, decimal MB/s:

| Declared rate | Bytes/rate service time | What it establishes |
|---:|---:|---|
| 11.7 MB/s | 1.264532 s | PI-only requirement at that historical pipeline-rate assumption. |
| 14.76 MB/s | 1.002373 s | Essentially no one-second budget remains under this assumption; the approximate rate is not a universal bound. |
| 19.46 MB/s | 0.760279 s | Faster recorded PI setting could leave time for other exposed work; no candidate-wide rate follows. |
| 18.545 MB/s | 0.797790 s | Sensitivity at one recorded loaded fast-PI point, not the candidate's measured bandwidth. |

The 10-24 fast-PI note records physical integrity passes over multiple sizes/alignments, CPU/SP load and an owner power-cycle follow-up. It should not be dismissed as a single uncontended point. It still does not certify this candidate's whole workload. The source note's seconds are nominal Count conversions. External calibration remains in [SCO-154](/SCO/issues/SCO-154).

For M-position verification, count actual committed outputs `A`, not proposal width `M`. A required wall accounting is `rate = total committed outputs / total wall time`, including draft, all verifier positions, repair/bonus, rollback, SD service and output. Byte traffic is shared tensors + head + routed-expert union **plus reloads** + per-position input/Engram requests. Replacing wall time by the largest engine busy time is only a lower-bound screen when dependencies can expose extra gaps. No full-candidate timing is inferred here.

## Three high-impact assumptions with weak physical support

| Assumption | Why it carries weight | Cheapest falsifier; decision rule |
|---|---|---|
| A useful distilled/QAT student remains useful and exact enough after the deployed INT4/Q6, INT8-KV, routing and head path. | Training can succeed while deployment changes routes or long-run output. Existing route sensitivity is HOST evidence of that bridge, not a quantified quality loss. | **HOST, 3–5 agent-hours:** extend packed parity to the actual graph; deterministic public/synthetic prefixes, free-running comparison and per-stage route/margin/CRC attribution. Fail the unchanged-reference deployment route on an unexplained token/state mismatch. When a student checkpoint exists, bind the active quality screen to this same export. No console needed to find the first counterexample. |
| Near-one-second stand-ins compose into a useful one-second candidate after head, real Engram I/O, storage layout and state operations. | Existing good timings have different weights, graphs, memory policies or timer boundaries. The ordinary PI byte screen already consumes the budget. | **HOST first, 3–5 hours:** construct the complete byte/dependency schedule and mark every unpriced event; replay deterministic work rather than invent durations. **Lead PHYS follow-up:** candidate-shaped shadow decode with CRCs and whole-step Count windows. Kill the proposed schedule if even the optimistic, explicitly bounded service floor exceeds one second per committed output; otherwise measure the unresolved term. |
| Batched verification obtains enough accepted outputs and expert reuse to pay for all rejected work and state. | A correct tile does not prove a causal whole-model batch. Uniform expert unions and Dory ngram acceptance are not a trained-student joint distribution. | **HOST, 3–4 hours:** one replay records accepted prefix, early-route readiness, expert union/reloads and live bytes together; force every rejection position on a deterministic target fixture. Kill the proposed batching policy if byte/output is no better than serial or exactness/liveness fails. Calibrated timing, not byte savings alone, decides promotion. |

## Eight new investigations, ranked by expected information per cost

Ranking and effort are **JUDGMENT**. Hours are active agent effort, not GPU hours or measured elapsed duration. “Now” means a new host-only Codex issue can begin immediately; “Lead PHYS” is a later session owned by the Lead, never permission for this audit. Details, limits and deliverables are in [candidate-tasks](/SCO/issues/SCO-157#document-candidate-tasks).

| Rank / ID | Question and method | Effort | Decision changed; kill criterion | Start / novelty boundary |
|---|---|---:|---|---|
| 1 / N1 | Does the complete student preserve the intended numerical contract? Extend prior dense parity to MoE/Engram-v2/rank-128/loop sharing; find the first stage/route divergence. | 4–6 h | Freeze exporter/representation or repair it. Stop promotion on any unexplained output/state divergence; do not relax tolerances after observing results. | **Now HOST.** Full graph ABI, beyond Q6 tile root cause and KD trainer glue. |
| 2 / N2 | Can the entire candidate execute its claimed schedule? Build a deterministic shadow decoder graph with all bytes, barriers, overlays and output/commit operations, then a host replay. | 4–6 h | Choose schedule/candidate; expose missing services. Reject a schedule with a failed liveness check or an optimistic calibrated floor above target. | **Now HOST; Lead PHYS later.** Full model trace, beyond [SCO-155](/SCO/issues/SCO-155)'s integrated bus-probe design and Tick instruction libraries. |
| 3 / N3 | Does actual Engram sector ordering meet consumer deadlines? Replay v2 hash traces against packed15 layout, cold/warm cache and finite buffers; prepare byte-verified SD playback. | 3–4 h + 0.5 h Lead | Select SD schedule/cache/packing. Kill a “hidden I/O” policy on any missed consumer deadline or wrong row; retain the serial baseline. | **Now HOST; Lead PHYS for latency.** Candidate access sequences, beyond prior SD8 and compute-only evidence. |
| 4 / N4 | Can speculative decoding commit/rollback *all* causal state exactly, including context 255→256→257? Differential full-recompute versus incremental transaction replay with forced rejection at every position. | 4–6 h | Permit M>1 exact verification; choose snapshot/delta ABI. Any post-rollback state or next-token mismatch kills that implementation. | **Now HOST.** Real model state, beyond the [SCO-23](/SCO/issues/SCO-23) toy verifier. |
| 5 / N5 | Are acceptance and expert sharing favorable together? Record committed outputs, proposed positions, route-ready events, union/reloads and working set on the same replay. | 3–4 h | Select batch width/drafter/regrouping policy. Kill byte amortization if actual bytes/committed output ≥ serial; no throughput claim from byte savings. | **Now HOST fixture; trained-student replay when available.** Joint measurement, beyond old Dory lookup and uniform-union formulas. |
| 6 / N6 | Is the asset map executable on the actual cartridge? Validate all read/write intervals, save/USB/DD exclusions and backed addresses; charge SD paging explicitly when flat SDRAM is exceeded. | 2–3 h | Choose flat image, repacking or paging; prevent silent weight overwrite. Reject any overlap/unbacked read or unimplemented bank assumption. | **Now HOST; optional Lead PHYS CRC replay.** Executable map validator, beyond RDRAM fit and repo cleanup. |
| 7 / N7 | Can conservative per-block bounds skip rank-128 vocabulary factors while certifying the exact same 16K argmax? Compare certified skipping against the existing full-scan/fused argmax, charging all bound metadata/work. | 3–4 h | Select an exact traffic-reduction path. Any unsound bound or token/tie mismatch kills it; retire pruning if total bytes saved vanish after metadata. | **Now HOST; Lead PHYS for timing.** Certified block skipping is new; fused argmax itself already exists and is reused. |
| 8 / N8 | Does a visible, prompt-to-output run remain exact and above target through context turnover? Prepare counter-wrap-safe long-run receipt, sparse telemetry, VI/text rendering controls and a bounded Lead recipe. | 3–4 h + 0.5–1 h Lead | Define final acceptance and expose long-run stalls/overwrites. Any corruption, restoration failure or sustained wall rate below target fails that run. | **Now HOST harness; integrated candidate needed for final PHYS.** Whole-run durability/output, beyond short PI soak and Count calibration. |

These are new experimental deliverables, not eight renamed descriptions of current work. Reuse prior implementations; N1/N4 need separate owned paths, N2 must consume rather than modify Tick's frozen calibration, and N3 must consume [SCO-155](/SCO/issues/SCO-155) rather than duplicate its controller design.

## Three ways the current roadmap can still miss the goal

The percentages below are **subjective conditional judgments**, not measured frequencies: chance of the named issue remaining goal-blocking after the current lanes satisfy their local acceptance criteria, without additional corrective work. They overlap, must not be summed or multiplied, and are not a forecast that the project can never succeed.

| Failure | Probability | Early detector |
|---|---:|---|
| The useful-quality floor requires a larger active model/head or more precise state than the throughput/fit candidate permits; alternatively the packed path changes the behavior that made the trained model useful. | **45% JUDGMENT** | N1 plus the matched CE/KD screen: bind checkpoint/export hashes and compare aggregate quality and public free-running fixtures before another long training investment. A good teacher score alone does not settle this. |
| Serial dependencies and unpriced epilogues, real SD requests, cache maintenance, output and queue drains consume the remaining one-second budget even though each component lane succeeds. | **40% JUDGMENT** | N2's unpriced-event ledger and whole-step replay; N3/N7 isolate the largest missing consumers. Require a single timer boundary and avoid adding overlapping busy spans. |
| The model needs M>1 to amortize traffic, but correct full-model rollback, early-route dependence, expert divergence/reloads and poor draft acceptance eliminate the gain or the concurrent layout no longer fits. | **35% JUDGMENT** | N4 forced-reject/ring tests and N5 joint route/acceptance trace. A locally correct Q6 tile and a serial strict-fit layout do not close these conditions. |

## Lead dispatch: next two hours and 13:00Z

**Next two hours (from this ~09:00Z audit window):**

1. Apply the existing scoped receipt/verification analysis where supported to the already completed 09:04Z/09:06Z Q6 captures; retain their marker, readback and raw hashes. The Lead already recorded both in `41c48abe`. Distinguish numerical diagnostic pass from strict/Tick acceptance, and correct the timer exclusion prose. Continue existing calibration with disjoint evidence; do not repeat the completed correctness action because an older host-outcome paragraph lags it. Tick remains optional for physical acquisition; missing calibration limits timing claims rather than creating another console gate.
2. Keep [SCO-132](/SCO/issues/SCO-132), [SCO-133](/SCO/issues/SCO-133), [SCO-139](/SCO/issues/SCO-139), [SCO-140](/SCO/issues/SCO-140), [SCO-145](/SCO/issues/SCO-145), [SCO-146](/SCO/issues/SCO-146) and [SCO-154](/SCO/issues/SCO-154) with their owners. The 09:01Z snapshot already had uncalibrated pipeline libraries committed at `f8c634b8`, with a later preregistration correction at `d5c638da`; these are implementation progress, not physical validation. Resolve the Engram-v2 flag interpretation in the fit lane before it drives a redesign.
3. Dispatch **N1, N2 and N6** as bounded host issues with separate path ownership and two-hour checkpoints. They can reject an incoherent model/runtime/storage contract cheaply. N1 starts on deterministic fixtures if no trained student is available; it does not wait for training. Add N4 if an incremental-state owner is available. These are recommendations only; this audit creates no issues or agents.
4. Let the authorized teacher/KD owners use the existing WRX execution/admission path. At the inspected checkpoint shards and a paired trained result were not yet evidenced. Do not request repeated privacy/training approval; retain current resource admission, UNCLEAN residuals and role filters.

**Hold for the 13:00Z high-gear push:** expand N3/N4/N5/N7/N8 after the first ABI/schedule/map outputs establish concrete interfaces. Promote N2/N3/N7 host packages to Lead-owned physical tests as soon as each is ready; 13:00 is a compute/dispatch expansion point, not a new console approval stage. Feed the bus-probe and RDRAM competing-explanation outputs from [SCO-155](/SCO/issues/SCO-155) / [SCO-156](/SCO/issues/SCO-156) into these packages. Reserve the final N8 candidate run for a genuinely integrated artifact; its harness can be built immediately. Console time need not be artificially scarce or capped.

Keep Mamba2 and diffusion research active. Require a take-forward decision tied to their own compute/state/quality contracts; neither receives an assumed speed or quality advantage from its name. Fully resident dense candidates remain outside owner scope. No new GPU action is proposed by this audit itself.

**Cutoff/handoff:** no new Codex work or continuations at/after **2026-10-29 18:00Z**. Each new issue must leave its checkpoint, exact next command, missing evidence, artifact hashes and ownership before cutoff. If work resumes later, first refresh the live issue results and the new Q6 capture classification, then resume N1/N2/N6 interfaces; do not restart completed diagnosis. No ongoing monitor or future automatic work was scheduled here.

## Source register and verification

Primary project locators, all under `R` unless prefixed `W`:

- Objective/authority: `SPEC.md`, `docs/PLANNING_ITERATIONS.md`, current workspace `AGENTS.md`; mission/slice SPEC and PROGRESS files. `docs/CURRENT_PROGRAM_STATUS.md` explicitly marks itself historical.
- Kernel: `benchmarks/n64/rsp_multipos_i4_probe/RESULT.md`, assembly, linked-address regression; commit `74b0fd3a`; original and 09:04Z private run bundles above. Raw digests and candidate ROM identity were rechecked, not merely copied from a status file.
- Physical stand-ins: `docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md` (synthetic weights, four timed tokens/accepted session); `2026-10-21_sol11_engram_real_physical_results_v1.md` (real operation/hash/row path, raw card rows with sanitized scales, not a trained table); `2026-10-21_sd_pi_overlap_physical_results_v1.md`; `2026-10-21_cdb3_sd_bram_physical_results_v1.md`; `2026-10-24_fast_pi_soak_v1.md` including its later parts.
- RDRAM: `2026-10-29_rdram_stock_baseline_v1.md`, `2026-10-29_rdram_geometry_expansion_v1.md`, `2026-10-29_rdram_transfer_curve_expansion_v1.md`, `2026-10-29_rdram_boundary_attempts_failed_v1.md`; geometry `main.c:220–228` supplies timed PI settings. Boundary 1,089-case attempts remain failed; the accepted 152/323-case captures are separate experiments.
- Memory/traffic: `2026-10-27_lightning_teacher_match_plan_v1.md` §§6b–6d; corrected champion preregistration; `W/strict_rdram_candidates.json`, tool/output and `RESULT.md`; [SCO-133 report](/SCO/issues/SCO-133#document-report). A source-derived scenario is not a real allocation timeline.
- Simulator: `codesign/event_sim/multiposition_v1/RESULT.md`, `multi_position_v1.py:46–120` and champion IO constants; `codesign/pipeline/README.md`. The new CPU/RSP libraries have neither a vector-value oracle nor calibrated DMA/cache-coherence/whole-token behavior.
- Model/state: `t64cs_hybrid.py:100–120,395–420,570–657,775–834`; draft architecture JSON; student progress; existing dense parity and grouped-decoder admission tools; acceptance replay note; [SCO-23 host proof](/SCO/issues/SCO-23#document-host-proof). [SCO-22 successor handoff](/SCO/issues/SCO-22#document-successor-handoff) closes a coordination container, not the Tensor64 goal.
- Cartridge primary source: `/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/source/docs/01_memory_map.md`, `fw/rtl/n64/n64_pi.sv`; captured source revision `a1e7996d2cbece686820a5c785029c68514f17b0`, with project A2 corruption/fix evidence. The old 512MB study is a locator to these sources, not authority for its projected paging throughput.

Reproduction: `python3 /Volumes/NVM/Paperclip/workspaces/tensor64/sco157_audit/verify_evidence.py`. It writes only inside that directory. This audit checked **7/7 raw capture digests**, rehashed the new candidate/readback ROM, independently aggregated **256** new Q6 samples across two boots and checked their error/oracle/cross-boot hashes, and recomputed **8/8** declared matrix rows plus conditional PI arithmetic. These are identity, parsing and arithmetic checks; strict physical verifiers and training/quality tests were not rerun. Full source hashes, sizes, capture identities and calculations are in `evidence-manifest.json`, `q6-new-capture-summary.json` and `arithmetic.json`.

**UNCLEAN / owner-accepted residual risk:** legacy 178 train / 4 validation hits unmapped; 297 train / 2 selection lexical exclusions retained without a clean-data claim; semantic/near-duplicate, source-family and SFT all-turn coverage unresolved. No private corpus text is reproduced. Never train on or score the lockbox role. This audit has **no independent review**, and adds no review or privacy gate.
