# Phase 5 — ranked path toward 2 tok/s

## Decision

**The available evidence does not yet establish a physical ≤500 ms/token implementation at equal or better quality.** It does establish a useful ordered program: measure the real paired-kernel/codec cost, deliver an unchanged-model ≤750 ms milestone through lossless transport or protected faster PI, and then choose between a quality-tested precision change and exact two-position verification. Do not fund a wide architecture sweep or adopt a nominal 500 ms simulation crossing as a finished result.

The current trained physical counter run is **MEASURED 778.213142 ms/token, 1.284995 tok/s**. Existing retained receipts independently verify **16 prompts and 2,048/2,048 token-ID/logit-CRC records** against the integer host oracle. The strongest current unchanged-model byte evidence is a host lossless screen: **56,480 exact tile round-trips**, with **14.395599% worst-route chain-byte reduction** after metadata and alignment. That is a real result, although no RSP decoder exists yet.

The useful near-term targets are **MODELED 677.276885 ms without an FPGA flash** for those measured encoded sizes, no extra weight cache, and an assumed 64-tick/group decoder; **656.060096 ms** for protected five-cycle PI alone; and **553.802581 ms** for the measured lossless sizes combined with five-cycle PI and a conditional shared cache at the same decode price. These are priced-only Tick sensitivities, not promised console timings. The cache combination still needs legal codec boundaries or its extra gather work priced. The no-cache 677 ms case avoids that particular uncertainty.

For the literal 500 ms goal, all-streamed Q3 plus five-cycle PI and complete-Q-matrix residency reaches **492.085867 ms only with zero added decode work**; **15 extra CP0 ticks/group gives 499.924587 ms**, while **32 gives 508.808469 ms**. Quality is unproven. The current evidence supports a testable candidate and a clear falsifier, not a claim that equal-quality 2 tok/s has been solved.

## Delivered evidence and navigation

- `01_ledger.md` and `ledger_receipts.json`: measured trained resource/window ledger, separate source-derived and modeled inventories, PI-zero counterfactual and unknown occupancy.
- `02_levers.md`: hardware, gateware, layout, schedule and architecture inventory with opened primary-source locators and first experiments.
- `02_lossless_screen.md`, `scan_lossless.py`, `lossless_screen.json`: exact-ROM host compression screen, matrix/scale accounting and worst-route sizes.
- `03_tick.md`: executable scenario definitions, **14 passing focused tests**, scope limitations and **81 initial replay cases**. The additional no-cache milestone in this phase makes **82 replay cases including repeated confirmations**, not independent physical experiments.
- `04_quality.md`, `quality_checks.json`: current parity, historical quality evidence, E3/KD caveats and noise-aware experiment sizing.
- `04_speculation_constraints.md`: exact early-routing dependency, loop/KV/sampler requirements and the two-position expert-union memory problem.
- `decision_metrics.json`: mechanically derived rates, margins and the selected scenario/report mapping.

Phase commits before this synthesis are `cc51c488` (ledger), `286c08e9` (inventory/packing), `34e28159` (Tick), and `804ad4ba` (quality). The final synthesis is recorded by the path-scoped commit containing this file on main. All new code is additive; existing calibration and shared Tick modules were left unchanged. No console, FPGA flash, training, model server, push or outside dispatch was performed. The brief's repo-only scope took precedence over generic external archive/ledger instructions.

## Pareto table: time, quality risk and work required

Only the first row is a new verification of an existing **PHYSICAL** result. Every other numeric timing is **MODELED** by the committed Tick runner. Costs below describe work packages rather than invented GPU-hours, console-hours or monetary quotes. “Exact” means the change can preserve the existing model if implemented and verified; it does not mean the candidate implementation already exists.

| Candidate | ms/token | Quality risk | Principal cost / limitation | FPGA flash? |
|---|---:|---|---|---|
| Current trained ROM — PHYSICAL | **778.213** | Incumbent; integer parity established, fresh absolute quality panel still needed | No new implementation | No |
| Five-cycle PI, same bytes/model | **656.060** | Exact if transfers remain correct | Protected RTL timing closure, bus constraints and physical validation | **Yes** |
| Actual lossless sizes, stock PI, no cache, +64 decode ticks/group | **677.277** | Exact decompression can preserve model | Bounded decoder, packed three-slot ABI, real decode cost and memory fit | No |
| Actual lossless sizes, stock PI, 524,160 B cache, +64 ticks | **650.353** | Exact in principle | Same decoder plus legal cached ranges; generic prefixes may split a codec tile | No |
| Actual lossless sizes, five-cycle PI, same cache, +64 ticks | **553.803** | Exact in principle | Combines the two preceding implementation risks; does not reach 500 | **Yes** |
| Q3 FFNs only, Q4 attention, five-cycle PI, 759,680 B cache | **513.086 / 534.544** at +0/+64 ticks | Unproven; preserves parameter count, changes representation | QAT/quality study plus mixed decoder and cache ABI | **Yes** |
| Q3 all streamed weights, five-cycle PI, complete Q matrices resident | **492.086 / 508.808 / 525.531** at +0/+32/+64 ticks | Unproven; attention also changes | New kernel, 993,280 B legal matrix residency, trained integer evaluation | **Yes** |
| Q2 all streamed weights, five-cycle PI | **471.485**, zero added decode assumed | High; no same-quality local result | New numerical representation, substantial QAT and decoder work | **Yes** |
| Shared448/expert384 FFN-A, five-cycle PI | **495.768**, traffic-only sensitivity | High; explicitly smaller active and total neural capacity | New model; compute is not a compiled new-shape schedule | **Yes** |
| More aggressive four-cycle PI plus actual lossless/cache/+64 | **522.016** | Exact only if hardware is correct | Hardware path not demonstrated; still misses 500 in this scenario | **Yes** |
| Exact two-position verification | **Unpriced** | Exact target semantics possible; acceptance unknown | Causal verifier, rollback, expert-union leases and a new Tick graph | No inherent flash requirement |
| Teacher/tokenizer/KD improvement at unchanged runtime shape | **No independent time saving assigned** | Potential improvement, no demonstrated compensating credit | Corrected paired learning experiment; native-tokenizer costs must be measured | No |

The final three rows are not alternate 500 ms solutions. Q2 and FFN-A cross in incomplete, optimistic timing cases without satisfying the quality condition. Four-cycle PI is unavailable hardware, not an adopted next step. Exact verification remains an important unchanged-target branch precisely because its implementation and timing have not been smuggled into a divisor on serial token time.

## Why the remaining gap is real

### Moving bytes is necessary, but cannot be the only accounting

The reference graph carries **13,786,880 chain bytes in 20 logical requests**, with **708.197120 ms** of fitted PI demand. The trained token-window counter observes **13,765,338 bytes** and a software PI window rather than complete physical occupancy. Neither the router asset, the head nor the Engram projection belongs in new per-token PI savings: they are already resident. Nor does 512 MB of SD backing imply 512 MB of fast cart SDRAM; the current cart exposes 64 MiB SDRAM.

All twenty fitted request intercepts total **0.024733 ms**. Existing strict headroom plus the tested scratch reduction gives only **19,600 B**, worth at most **1.006767 ms** of isolated data-only PI service if it all becomes useful once-per-token residency. Those are supporting changes, not the main path.

When PI prices are set to zero, the same incomplete graph still costs **456.607936 ms**. This is not a physical lower bound, but it explains why increasingly large byte reductions eventually stop producing proportional cadence gains. CPU/RSP/SP work that overlaps PI does not vanish when PI becomes faster.

### A complete-matrix Q3 recipe is concrete, but has almost no proven margin

The closest same-parameter-count recipe is specific:

1. Re-encode all streamed code payloads in Q3 while keeping existing scales/norms: **10,387,200 B/token** before residency.
2. Keep three encoded slots, freeing **1,019,904 B** from the current ring.
3. Reserve **8,192 B** for the new decoder/code/table/staging budget; pin the full first Q matrix of each layer, **99,328 B each, 993,280 B total**. This ends at real matrix boundaries and leaves **38,032 B** within this conditional memory budget.
4. Fetch the remaining **9,393,920 B/token** with the proposed five-cycle PI path, preserving routing, two-loop reuse, 256-token hot KV and the existing head/sampler.
5. Measure actual decoder and memory-system costs, then reprice. A decoder must fit the RSP's instruction/data-memory constraints or account for extra overlays and staging; the 8,192 B RDRAM reserve is not proof of that fit.

The +15-tick case leaves only **0.075413 ms/token** below 500. Those fifteen CP0 periods equal **20 RSP clock periods per incremental group**, under the nominal clocks. The group is the 32-output by 64-input runtime compute unit; it is not the smaller 512-weight scale block. This is a stringent implementation budget, not measured feasibility.

For the nearby generic-cache case, applying the measured synthetic PI SP-DMA-stress/idle ratio to the PI slope changes the +15-tick result to **502.834027 ms**. That stress ratio is not a bound for production, but it demonstrates that the nominal crossing is fragile even before the **25,618 unpriced events/token** are resolved. Never call absence of a price absence of work.

### Calibration uncertainty can change the decision, so measure it first

The production runtime already uses paired code. The legacy graph's 608-tick group and the newer standalone paired probes that round to 435 have different kernel/observation scopes. Replacing 608 with 435 is not another implementation speedup. The paired-body reference would predict **759.267179 ms** against the trained **778.213142 ms**, a **18.945963 ms** gap. The legacy reference gap is **4.124246 ms**. Those differences cannot be applied as universal offsets to compressed models: errors can compensate and move between critical and hidden work as the schedule changes.

The favorable all-Q3/cache/+64 sensitivity with the 435-tick body is **458.058859 ms**, which is exactly why a kernel/service-scope experiment has higher information value than assuming the conservative 15-tick budget is an immutable hardware limit. A justified in-situ decomposition could make Q3 attractive, or reveal enough missing work to reject it. Current evidence supports neither conclusion. Preserve both sensitivities and reprice measured mechanisms.

## Cheapest ordered path

1. **Keep the current trained ROM as the physical control.** The ledger, exactness recheck, lossless scan and initial Tick pricing are now complete.
2. **Run the production-schedule codec/service probe below.** It decides whether lossless transport or Q3 can fit the real compute/memory budget before GPU spending.
3. **Pursue the ≤750 ms milestone with unchanged weights.** Choose the codec route if its measured service is viable; proceed with guarded five-cycle PI timing closure in parallel. Neither branch depends on retraining.
4. **Compose only measured wins.** Reprice the proven codec, lawful resident ranges, PI slope and actual command/SP costs; do not add individual deltas from unrelated runs.
5. **Test selective Q3 as the first learning contrast if the kernel is viable.** Broaden to all-streamed Q3 only if measured timing requires it and quality evidence supports it.
6. **Run the exact two-position host-verifier screen independently.** If it proves feasible, price its causal graph and acceptance traces; it needs no initial new teacher or drafter training.
7. **Select the first candidate that satisfies both constraints.** If neither path closes, retain the demonstrated intermediate system and record 500 ms as unmet; do not quietly substitute a smaller model.
8. **Confirm on the physical console with fresh quality evidence.** The speed result must be sustained accepted/generated tokens, including input/SD/Engram/head/sampler work and guards, with the required 256-token resident KV.

No ordering above requires waiting for E3 or a large KD campaign to complete before useful unchanged-model engineering. The two-position verifier likewise does not depend on a successful FPGA flash or Q3 training.

## The single first experiment

**Build and measure one format/service probe using the production paired GEMV body and production-style interrupt-chained PI traffic: current Q4 control, one exact lossless format, and one concrete packed-Q3 format.** This is one preregistered format comparison, not an architecture sweep. Use the actual current matrix/tile shapes and scale layout. Reuse the existing paired/IRQ probe structure, but preserve its source/build identity and explicitly separate resident-body, full-command and SP-DMA observations.

Start with host packing and an independent decoder oracle. The lossless arm must recover every original code and scale; the Q3 arm must match its own explicitly quantized integer oracle. A Q3 tile need not equal the old Q4 tile numerically; that is a later model-quality question. Check worst-case escapes, sizes, offsets, memory leases and 4 KiB RSP IMEM/DMEM fit, including existing command/activation state. A successful host check prepares the one console comparison; it is not a console timing claim.

The physical comparison should retain identical transfer geometry, input data, outputs and measurement windows within each representation; bracket candidate measurements with the current Q4 control. Capture raw bytes/requests, PI issue/completion observations, body slope, full-command cost and DMA overlap, with instrumentation controls. Keep the CPU Count observer/interrupt contribution explicit rather than relabeling a full-command wall time as exclusive RSP service. Test under the real alternating shared/expert chain, not only an isolated 64 KiB polling loop.

This experiment answers two decisions at once: whether the model should use a legacy or production paired service decomposition, and whether an actual codec fits the remaining critical-path budget. It spends **no GPU training run**, can falsify a whole family of expensive low-bit training proposals, and tests the unchanged-model route to the intermediate milestone. The exact-weight compression screen has already been performed; repeating it is not the next step.

## Quality decision contract

For exact hardware/layout/lossless changes, unchanged code bytes, scales, numerical order, sampler/history and bit-exact integer outputs are the strongest quality-retention evidence. Validate the full baseline logit CRC and token IDs on the existing development panel, then use new cases for physical confirmation. Neither changed cache placement nor changed code layout is automatically timing-neutral; guard and interference results remain part of the physical comparison.

For Q3/Q2, altered topology, head rank, tokenizer or KD training, compare the candidate's **own exported integer runtime** to its host oracle, and compare its language quality to the current student on a common held-out panel. Requiring the lossy model to reproduce every baseline logit would conflate correctness with quality; accepting its own exactness alone would ignore quality. Use both checks for their separate purposes.

The provided short-run answer-BPB SD is about **0.27**, not a measured paired-difference variance for the mature student. Even assuming paired correlation 0.9, the optimistic normal planning calculation requires **37 pairs** to exclude +0.05 BPB harm with one-sided 5%/80% power. Three matched 50M-token continuations per arm total **300M tokens** and can detect collapse or estimate retention/variance; they do not establish tight equality. Missing independent pretrained prefixes cost extra and must not be hidden inside that budget. If only the incumbent checkpoint exists, label the first branch an implementation/retention screen.

Prefer longer useful training, common-data paired controls and a smaller predeclared contrast over hundreds of noisy short runs. Measure actual seed-level paired variance before choosing the confirmatory budget. Do not treat document bootstrap as extra training seeds or non-significance as equality. Positive noninferiority tolerances are possible future choices, not already-authorized quality sacrifices. The existing partial KD result did not pass its gain gate, and the tested independent 12K tokenizer lost to p1-16K; neither supplies a free recovery credit.

Keep tokenizer/KD work off the critical runtime path. A selected student must run its own native tokenizer and head; teacher bridges remain off-console. For the owner-vetted English target, report BPB and meaningful response quality on common normalized bytes, plus physical milliseconds per answer/byte. Improving bytes per token may improve answer latency without meeting the literal 500 ms/token target; shrinking vocabulary can improve a misleading tokens/s figure while lengthening answers.

## Eight concrete work slices

### 1. Measure the production paired-body and codec costs

**Owner lane:** hardware seat. **First experiment:** the Q4/lossless/Q3 format/service probe described above, at current stock gateware and current DOM1 timing. **Done when:** source-bound host oracles and console observations distinguish body, command and DMA costs; actual decoder overhead and memory use are recorded; the opt-in Tick inputs reflect those scopes and preserve held-out misses. **True prerequisites:** current paired kernel/format sources and a console slot. No new model training or FPGA image is required.

### 2. Close and validate the stale-response-protected five-cycle PI path

**Owner lane:** hardware seat. **First experiment:** reproduce the guarded critical path on a pinned RTL/constraint set and compare one targeted register/guard implementation, retaining the real-arbiter stale-response regression. **Done when:** the protected design meets the intended fabric timing, explicitly accounts for PI I/O constraints, and a separately owner-approved physical flash/test demonstrates correct faster reads and current-ROM parity. **True prerequisites:** an internally correct outstanding-request/epoch protocol; owner approval is needed only for the future FPGA flash. The unguarded 100.351 MHz report and older copied RESULT files do not satisfy this slice.

### 3. Deliver exact compressed transport and a packed three-slot ring

**Owner lane:** a Codex build lane. **First experiment:** implement the chosen bounded codec and host property/oracle checks on the current export, including raw fallback and complete tile/matrix boundaries. **Done when:** all codes/scales decode identically; the packed ABI preserves both-loop last-reader leases; maximum live allocations, RSP memories, code/tables and DMA staging fit; measured kernel service admits a legal ≤750 ms candidate in Tick. Full-runtime physical acceptance follows in slice 8. **True prerequisites:** exact export/geometry is already available; kernel admission uses slice 1's measured costs. Faster gateware is optional for the first milestone.

### 4. Run one noise-aware Q3 quality contrast

**Owner lane:** tokenizer/training seat. **First experiment:** current INT4 versus selective shared/routed-FFN INT3, same tokenizer/head/attention/Engram and matched data order, using the cheapest available correctly labeled prefix/seed pilot. **Done when:** the exported integer candidate is numerically correct, seed-level paired quality/variance and generation behavior are measured, and a confirmatory equal-or-better-quality decision is supported or the arm is explicitly rejected/inconclusive. **True prerequisites:** a viable, priced Q3 decoder/export contract and a frozen current-student quality panel. Do not require an FPGA flash merely to learn whether Q3 retains quality; do not run a large GPU trial before kernel feasibility.

### 5. Prove or reject exact two-position weight reuse

**Owner lane:** a Codex build lane. **First experiment:** an opt-in two-position host verifier using unchanged integer kernels, with serial IDs/logit CRCs/router gates/KV/sampler-state comparison through acceptance, rejection, EOS and context boundary. **Done when:** the causal schedule, expert unions, max-live-byte leases and rollback are correct, and a new opt-in Tick graph prices proposal/verification/rejection rather than dividing serial time by two. **True prerequisites:** current model/oracle sources, already available. This branch is independent of Q3 training, E3, and new gateware. The current early router permits the causal ordering, but the two-loop union must survive or every refetch must be charged.

### 6. Establish the quality comparator and continue corrected teacher/tokenizer learning

**Owner lane:** tokenizer/training seat. **First experiment:** bind a source-disjoint integer-runtime evaluation panel to checkpoint `81bf07a6`, then apply the corrected E3 paired-byte protocol to its one intended tokenizer contrast. **Done when:** baseline and candidate metrics use frozen native tokenizers, valid held-out clusters, consistent byte/loss weighting and comparable data exposure; any KD claim has its own paired evidence. **True prerequisites:** provenance-clean data and fixed scoring/normalization contracts. This supports quality decisions and may improve the unchanged architecture; it is not a prerequisite for exact transport or gateware work. Do not count a teacher-side adapter as an N64 runtime module.

### 7. Compose one physically plausible 500 ms candidate

**Owner lane:** a Codex build lane. **First experiment:** reprice the winning *measured* kernel, bytes, routes, memory leases and PI service in an opt-in graph, including its actual SD/input/command dependencies. **Done when:** one candidate has a complete implementation plan, sufficient modeled margin under justified sensitivities, a matched quality result if it changes the model, and a pinned host-tested ROM ready for physical comparison. **True prerequisites:** the chosen branch's actual components, not completion of every slice. For a Q3 route use slices 1/4 plus its own Q3 packed-ring/whole-matrix-residency implementation, optionally reusing slice 3's ABI/lifetime work; a viable lossless codec is not a prerequisite. Use the faster PI component only if required; for exact verification use slice 5 and its measured kernel/schedule. If none passes, deliver the proven intermediate target and record 500 ms unmet.

### 8. Confirm sustained physical speed and quality

**Owner lane:** console. **First experiment:** interleaved current-control/candidate runs from pinned builds, with bank/guard checks and full retained token receipts; validate enough consecutive tokens to expose startup, steady operation and cross-token ownership. **Done when:** a physical sustained candidate meets ≤750 ms for the intermediate milestone, or ≤500 ms for the final target, and its exactness/quality condition holds with the required hot KV. Record PI bytes/requests and resource observations with their scopes, and retain failures. **True prerequisites:** only the selected host-verified candidate, its bank/quality artifacts and a console slot; explicit owner approval additionally applies if that candidate requires an FPGA flash. An emulator, isolated kernel or simulator crossing does not complete this slice.

## Branches deliberately left unpriced or deferred

More experts at unchanged active width, larger Engram tables and better KD can improve quality without proportional chain bytes, but router/lookup costs and quality need measurement. Smaller experts with more total experts may preserve total parameters while reducing active computation; that is not established as equal quality. Head/vocabulary changes require a native-tokenizer/quality/working-set model; the existing head is resident, so subtracting its asset bytes from today's PI stream is invalid. Further recurrence needs useful retained weights, because the present two loops already reuse each load. FPGA compute, CPU overclock, wider PI and extra fast cart banks have no compatible calibrated implementation in this evidence set.

Exact multi-token verification is logically viable under `prev_token_early`, which publishes routes after the first shared pass rather than final hidden state. But retaining the worst-case two-position, two-layer expert union needs **3,748,096 B** against **4,136,064 B** of current ring payload; the proposed packing would repurpose the third slot and sacrifice its ordinary prefetch capacity. Four-position union needs **5,729,536 B**, which does not fit that payload. Those are allocation/traffic calculations, not latency. The old multi-position analytical study is not substituted for the required new Tick graph.

## Exact verification commands

From `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
python3 docs/research_notes/2026-11-11_path_to_2toks/reproduce_ledger.py
python3 docs/research_notes/2026-11-11_path_to_2toks/reproduce_quality.py
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m unittest codesign.tick_e2e.test_analyze_path_2toks -v
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_path_2toks --scenario baseline --scenario fast_pi --scenario pi_zero
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_path_2toks --scenario-file docs/research_notes/2026-11-11_path_to_2toks/no_flash_scenarios.json --scenario zlib_stock_no_cache_decode64
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_path_2toks --scenario-file docs/research_notes/2026-11-11_path_to_2toks/whole_q_cache_scenarios.json --scenario fast_q3_whole_q_decode0 --scenario fast_q3_whole_q_decode15 --scenario fast_q3_whole_q_decode32 --scenario fast_q3_whole_q_decode64
```

The full-sweep, actual-encoding, frontier and three-token commands are in `03_tick.md`; host compression reproduction is in `02_lossless_screen.md`. All runtime claims in this plan have a scenario name and saved inputs. Unpriced branches carry no invented milliseconds. The next single action is slice 1's production-schedule format/service probe.
