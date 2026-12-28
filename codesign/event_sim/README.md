# Tick: Tensor64 event-based simulator (panelist front door)

Start new models with [Keras 3 or ONNX graph inspection](n1_keras.md).
The general reader preserves calls and data dependencies. Only supported
model families get projection costs or a hardware schedule.

For N1, start with the [Keras Functional input](n1_keras.md) and
[ordered expert-route accounting](n1_routes.md). The current N1 structure
is supplied by the training graph. Tick and the M19 planner supply hardware
costs and placement. Older ONNX material remains available for reproducing
historical work. No ONNX export is needed for N1.

For the three-pass L1 MoE, see [L1 decode and PI timing history](l1_tick.md).
The L1 default is **E3fix 5/3/15/0 at 22.86 MB/s**. Stock requires 5/4/15/0.
Legacy frozen predictions retain their original assumptions.

## From a trace to a buffer choice

The N1 planner, Image C and v6 share [PI page cuts](pi_cuts.py). Each adapter
specifies the request cap and piece boundaries. [Tick](resource_dag.py) prices
the dependency chain and schedules competing resources. The [CP-SAT
planner](cpsat_pipeline.py) can delay a status read until its known signal
time. Its result identifies these `deferred_polls`. Replay the original polls
with `replay_with_effects` when media timing changes to charge missed reads.

Inspect the first peak of each recorded or modeled Image C trace with the
existing comparison directory as `RUNS`.

```sh
python3 -m codesign.event_sim.sc64_tail.modeled_events "$RUNS" |
  python3 -m codesign.event_sim.buffer_replay
```

[Buffer replay](buffer_replay.py) keeps the cartridge slot from publication
through its last PI reader. The RDRAM destination lives from the first PI
launch through the consumer. A transfer started during the previous band
can require a second destination. Addresses remain unknown where unobserved.
Each live buffer has a `lease` for [window search](buffer_search.py). Use one
clock and origin for competing choices. Reprice any change in placement
that alters service times. The peak applies to this schedule only.

## Search a reader without choosing buffer counts

Run `python3 -m codesign.event_sim stream < jobs.json` from the repository
root. The following synthetic case takes 56 ticks with one page and one
destination. Increasing either alone leaves 56 ticks. The joint choice
takes 40 ticks. [CI exercises this exact entry](test_buffer_stream.py).

```json
{"schema":"tick-stream-v1","cart":[[0,262144]],"ram":[[0,1024]],
 "sd_blocked":false,"check":0,"copy":1,"sd_tail":0,"jobs":[
  {"sector":0,"sectors":1,"edge":null,"cpu":8,"checkpoints":[4],"prices":[[0,8,0,8,0]]},
  {"sector":1,"sectors":1,"edge":"within","cpu":8,"checkpoints":[4],"prices":[[0,8,0,8,0]]},
  {"sector":2,"sectors":1,"edge":"within","cpu":8,"checkpoints":[4],"prices":[[0,8,0,8,0]]}]}
```

* Give half-open byte ranges in separate address spaces. Optional
  `cart_occupied` and `ram_occupied` subtract holds. Each cartridge page is
  128 KiB. Each RAM landing fits the largest request including `retained`
  (0 or 512 bytes). A hole may split a pool.
* Use Count ticks throughout. Each job has one or two price samples in the
  order SD submit, SD wait including the non-overlappable `sd_tail`, PI
  setup, PI wire, restore. `check` prices each poll and `copy` the retained
  sector move. `checkpoints` are cumulative ticks of useful CPU work
  strictly inside `cpu`. An empty array forbids interior checks.
* `edge` states when an address is knowable. Start at null. Use `within`
  inside a projection, `between` for known successive matrices and
  `routed` for an already selected expert. A new null breaks the chain.
  Tick compares these three scopes separately. A hardware adapter must
  uphold the corresponding address, ownership and progress assumptions.
* The output includes a rechecked placement, timing by allocation and
  the resource frontier. `--deep` tries every integral checkpoint period.
  `--workers N` distributes scheduling strategies within one request.
  This searches FIFO policies, with one SD and one PI engine, without
  proving a global optimum over arbitrary instructions.

The [native search](v8_native_search.py) runs through
`python3 -m codesign.event_sim native --help`. Its nine inputs add the
physical charge tables, layout, control and CPU data needed for the
resident and wider bank comparisons. With no linked placement, ordinary
V8 callers probe pressure and label the result sizing only. The integrated
host also runs the [reader adapter](buffer_reader.py). Recheck it with
`python3 -m codesign.event_sim reader trace.json`. Its event order provides
no timing data. `public`, `packed` and `replay` forward to the corresponding
graph, T1 and trace CLIs. A trace replay reproduces observations.

## Locate V6 waits and headroom

The resource exporter, signed readout replacement and first-readout calendar
write `attribution` automatically. Run the same sweep on a saved trace with

```sh
python3 -m codesign.event_sim gaps trace.json --against control.json --intervals windows.jsonl
```

Both options are independent. The interval file must be new. Each line uses
source ticks, zero-based span indices and `wait:<resource>` indices into
`waits`. Follow the wait back to its required HEAD, release and confidence.
Totals, phases and layers use milliseconds. Sum each resource separately.
Concurrent wait and overlap tables describe the same elapsed time. A blank
lane can mean missing instrumentation, an unavailable input or a genuinely
free resource. Only explicit wait dependencies support a causal claim.

For synchronous expert reads, `synchronous_pi` groups the whole host and
transfer envelope by the constraint at the preceding consumer's entry.
New traces carry the exact piece, source, destination, required and returned
HEAD on the wait. Older exports use span labels and poll evidence, leaving
ambiguous cases unresolved. `--intervals` includes the per-piece evidence.
Split pieces share a checkpoint. Only the first fragment can be considered
for a single earlier issue. Its envelope is an opportunity to test, with
setup, restore, ownership and downstream dependencies still to charge.

`--against` checks the prediction, routes and output bytes. Positive
`ms_removed` means less time in a state. Inspect new waits alongside the
work freed even at equal elapsed time. For signed strips, `--suite score.json`
applies the output-only probe to later decisions of the matching suite.
It changes neither prompt costs nor stopping. The 10% perturbation uses
estimated PI windows and gives a sensitivity, not a measured speedup.

The separate native planner records foreground and overlapping ticks plus
denied issue attempts by phase in each selected plan's replay witness.
Attempt counts identify constraints and do not measure stall duration.

## Search one V6 token

Use the calibrated c128 resource-limits directory with the ordered body,
signed strips and Broad64 routes. From the Studio checkout run

```sh
python3 -B -m codesign.event_sim token "$ROOT" --id b01 --step 1 --workers 6 --out "$OUT"
python3 -B -m codesign.event_sim.v6_token_report "$OUT"
```

The first command runs on X570 and creates a standalone `index.html`. The
second only redraws saved results. Step 1 is the first prediction after
prefill. Earlier steps replay to reconstruct state. Select any later step
on the tape, including a terminal choice. No terminal is fed back. Use a
different output directory for each position. `--quick` takes a smaller grid.
On a second full grid pass `--reference /path/to/first/score.json` to the
report command to price the first choice without retuning for that token.

One fixed policy governs all twelve layers. The default crosses original
or depth-table service order, all four rank priority bits, three boundary
bits plus the inherited bridge rule, fragment grouping, five polling
delays and both activation and entry overlap switches. Grouped carries
pay 512 Count per new piece, with or without an intervening HEAD read.
First-gate overlap transfers the modeled rank issue and join fees to a
known warm source during normalization. Split-rank entry retains the
complete source boundary. O probes use equal work slices, 256 Count
each and a separate 512 Count sensitivity. A full replay checks the
selected combination, including earlier SD availability and terminal
leases. Candidate clocks require console tests.

`trace.json` and `best.json` work with `gaps`. `score.json` keeps the
isolated wins, removal costs, wait regressions, resource frontiers and
independent sensitivities. `grid.json.gz` keeps all positions within the
token by layer, order and plan, in Count except explicit bytes and counts.
Transfer sensitivities reduce expert SD or PI service by 10%, remove
visibility delay or reduce nonterminal expert consumer work by 10%, in
all combinations. They keep the source cuts and all observation checks.
The output probe is independent. Unknown startup and mixed RSP work
remain unresolved. A per-token minimum is an offline comparison.

## Replay the v6 dense head and expert chains

Use [resident history](image_c_sd_resident_history.py) to price the same
steady decode steps with different measured component costs. This is an
opt-in v6 projection. It leaves the N1 and L1 defaults above unchanged.

From the repository root, set `TRACE` to a [native v6 TSV](v6_trace.py)
and `RUNS` to the directory holding the decoded Image C comparisons.

```sh
python3 -B -m codesign.event_sim.image_c_sd_resident_history "$TRACE" \
  "$RUNS/pipe-full-head-measured/comparison.json" \
  "$RUNS/pi-full-resident-measured/comparison.json" \
  "$RUNS/chain-length-measured/comparison.json" \
  "$RUNS/chain-resident-measured/comparison.json" \
  --hot-prefix "$RUNS/chain-all-hot-measured/comparison.json" \
  --target-budget
```

The four positional comparisons supply the earlier 32,000-row head, the
matched retimed and resident heads, the one-to-four cold chains and the
K144 four-cold chain. The replay excludes step zero from each Q8 free-run
sequence and fits static placement on the other prompts. Only four-miss
layers use the K144 measurement. The kernel selection is separate from its
wall time. Input preloads already inside the chain must be counted once.

Read `layouts.full_usb.histories.static.scenarios` for the historical,
matched tile and resident estimates. `--hot-prefix` adds the matched
preloaded controls. With that input, `--target-budget` also reports the
remaining expert budget and scenario gaps at contexts 128 and 384. A positive
gap means the projected time exceeds the target. Omit both options for the
baseline output schema.

In each scenario's `count` breakdown, `fixed_body` includes routing at
2,400 µs per layer. `final_norm` is the separate 160 µs per token for
normalization before the output head. The original .313 report labeled
that same 7,500 Count as `router`. The budget reader accepts either key
and counts the cost once.

The head and chains are hardware fixtures. Timing a complete decoder would
also require the integrated layout, embedding gather and shared contention.
Do not add the gains of overlapping fixture comparisons.

## Replaying a frozen run with a local mirror

Use the original mount if available. For a private copy, set
`T64_CALIBRATION_ROOT` to the directory corresponding to `Tensor64-Private/working`.
Preserve subpaths. The A/B/C calibration resolver accepts only 28 inputs.
The separate PI-fast v1 speed resolver accepts 10 SD hold and scheduled traces.
It never uses v1 fast `p5_steady`. Both check every mirrored file against
its frozen SHA-256, preserve original path keys, and fail on missing, changed
or symlinked inputs. The held-out A/B/C scheduled data stays excluded.
A mirror does not redirect arbitrary private reads.

For the two legacy order tests only, point `T64_STRUCTURE_ROOT` at a copy of
`heldout_x5_v6/captures` with the two pinned g3l3 and g4l2 control traces.
Their event order is checked independently. All timing still comes from SOL10.
Set `T64_CPSAT_LONG=1` to include the longer schedule solve. With the test
dependencies available from the active interpreter, run from the source root.

```sh
python -B -m pytest -q -rs codesign/event_sim
```

Some optional hardware tests require additional canonical inputs. Missing
captures give no evidence about prediction accuracy. A passing schedule solve
validates the pinned instance and does not measure hardware.

**Tick = event simulation; Sum = frozen analytical forecasts; Pipe = planned pipeline tool.** Tick predictions are **SIM, not MEASURED-PHYS**. The old Sum freezes and their SHA256SUMS are immutable. Use a *separate pinned Git archive export* for each model/arm; no `.git` directory or Git invocation is needed by the CLI. The common Python 3.15 venv is read-only, calibration inputs are verified by SHA256, and with bytecode disabled the CLI writes only under its own `--out`. Choose independent output directories for all arms.

```sh
cd /path/to/pinned-Tensor64-export
P=/Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python
PYTHONDONTWRITEBYTECODE=1 "$P" -m codesign.event_sim.predict --groups 6 --layers-per-group 2 --loops 2 --ffn 1600 --pi fast --engram-reads 8 --out /Volumes/NVM/AI_Agent_Runtime/tmp/t64-panel/<model>/out
```

CSV batches accept hyphen or underscore headers (`groups,layers-per-group,loops,ffn,pi,engram-rows,engram-layout,moe-shared,experts,expert-ffn,top-k,engram-implementation,router-placement`). Example: `G6,6,2,1600,fast` under matching `name,groups,loops,ffn,pi` headers. Run with `--shapes proposals.csv --out /Volumes/NVM/AI_Agent_Runtime/tmp/t64-panel/<model>/out`. Outputs: deterministic `predictions.json` and batch `predictions.csv`; every numeric metric has provenance and evidence labels.

## Automatic freeze Perfetto traces (SIM-TICK by default)

For **new freezes**, the default authoring contract is to call
`publish_freeze_runs(freeze, runs, out)` from `freeze.py` when the
frozen predictions are finalized. Pass `FreezeRun(case, pi, prediction,
expected_ms, metadata)` records using the **actual Prediction objects** from
the freeze's calibration/policy/extension runs; expected_ms is the frozen point
forecast. This writes SIM-TICK Chrome traces **and a SHA-256 manifest
automatically** into `out`, with no separate post-hoc driver. A hermetic
test requires new `codesign/event_sim_freezes/*/freeze.py` files to call this
publisher. It is idempotent on identical outputs and refuses to replace
changed evidence.

For the two **historical immutable** A2 freeze scripts, use this adapter CLI to
reproduce their original calibration, policy, router placement and pinned
PI-rate inputs. It **does not rerun `freeze.py`**, refit a prediction,
read target capture times to schedule Tick, or modify frozen JSON/SHA256SUMS.
The adapter emits four Chrome traces (two programs × ctrl/fast PI) and a
manifest under **only** `--out`.

```sh
PYTHONDONTWRITEBYTECODE=1 python -m codesign.event_sim.perfetto_freeze \
  --freeze a2_pifast_v2_passend --out /path/to/new-freeze-artifacts/perfetto
# Once a matching physical capture exists, add:
#   --capture /path/to/capture-directory --capture-pi fast
```

Open the `*.sim_tick.json` in <https://ui.perfetto.dev>. It contains tokens
**1, 2 and 3** on CPU, ISR, RSP, PI, SD, and CPU wait lanes, each span tagged
`args.source=SIM-TICK`. Tokens 1 and 2 have complete start-to-start periods.
Tick's four-token simulation ends at token 3, so its final window is
`TOKEN_BEG` to `TOKEN_END`, **not an invented next token period**.

When `--capture` is supplied, the exporter **requires a completed physical
run receipt, `strict.json` PASS, matching freeze ROM SHA / PI mode, and all
expected cases** before accepting the verifier's `trace/<case>.json`.
Failed/incomplete captures may contain JSON but cannot carry the MEAS-PHYS
evidence label. Accepted captures add SIM-TICK versus MEAS-PHYS overlays for
complete windows 1 and 2, with each source in a separate process and its own
timestamp origin. The bundle pins receipt and strict-report SHA-256 hashes.
Captures never feed simulation scheduling. Future callers of the lower-level
`publish_freeze_runs(captures=...)` must separately verify their own capture
provenance. Supported frozen adapters are
`a2_pifast_v1` and `a2_pifast_v2_passend`; add adapters and pinned-input
tests for future freeze families. No retrospective Perfetto rendering
converts a post-hoc freeze into an independently pre-registered holdout.

## Supported timing and held-out evidence

- **Dense G5×2×R2 F1344, real Engram, ctrl/fast PI:** frozen B and fast-v3 control domains **HELD-OUT-VALIDATED** when registry matches. Fast PI hold **836.201 SIM ms/token** vs **835.497 MEASURED-PHYS** (n=3 strict), paired fast/control delta errors +0.249 ms p5 / +0.286 ms hold. **G4×2×R3 F1344 ctrl** shape PASS **n=3**: p5 +81.732 MEASURED-PHYS vs +80.129 SIM, hold +78.132 vs +76.048 (1.96% and 2.67% paired delta errors); sched is report-only, not separately PASS-labelled.
- **Dense G6×2×R2** and **FFN F1600/F1792** use source-generated middle-group/final-group sequencing, 64-row tiled GEMV scaling, and FFN-specific CPU work scaling. They are **EXTRAPOLATED**, **not ROM-tested**. Example G6 F1600 fast hold **1091.004 SIM ms/token**, estimated ROM **21,699,456 B**, high-water **8,139,760 B** (above strict 7,597,480 B, below current stretch 8,357,228 B). G6 F1792 breaches the present stretch estimate and is REFUSED for that runtime tier, **not permanently impossible on N64**.
- **A2 MoE G5×2×R2, shared F704 / E10×Fe640 / top-1, stand-in Engram, deferred router:** ctrl hold **956.385 SIM ms/token**, C physical gates PASS. Fast PI is **MIXED n=2**, never whole-domain validated: fast no-SD p5 **FAIL** (paired −51.506 MEASURED-PHYS vs −41.046 SIM; +10.460 ms, 20.3% error), SD hold **PASS provisional** (paired −42.608 vs −45.258; −2.650 ms, 6.2%; fast hold **913.851 MEASURED-PHYS** vs **911.128 SIM**). Both CLI timing labels remain **EXTRAPOLATED**, with each case's verdict in JSON/stdout. Third fast extraction failed due to META infrastructure; no third control capture. **No Sum retuning.**
- **General MoE** (real Engram+MoE, top-k above 1, other expert counts/widths, shared widths) has **ANALYTIC-ONLY parameter/image estimates and blank event time**. For top-k above 1, reported RDRAM is a *top-1-based lower bound*, with strict/stretch fit unknown; expert residency/scheduling requires design + measurement. Stand-in MoE totals use the real-v2 Engram *capacity scenario*, not physically measured stand-in table parameters.

**Overlap is not exposed as a validated Tick CLI choice.** Original ovl_r1 strict failure came from the CPU replay fixture using RSP chunk-packed WG/WU; only a derived verification with original CPU-layout weights now strict-PASS **n=1**. Timing replication remains PENDING. The immutable overlap freeze still predicts hold **761.032 SIM ms/token**, without post-hoc fitting (details: `docs/research_notes/2026-10-22_codesign_cutover_triage_v1.md`).

## Analytical limits, not universal hardware impossibilities

INT4 GEMV width multiples of 64 and choosing the expert at least one load ahead are **current Tick/A2 builder/scheduler coverage**, not laws of N64 hardware. Current target budgets: ROM image at most **64 MiB − 128 KiB save**, reserve the 1 MiB debug region at `0x3800000`, strict RDRAM **7,597,480 B**, stretch **8,357,228 B**, and SD table+reserved-prefix occupancy at most **512 MiB**. Actual layouts and RDRAM high-water need build/physical verification. The optional `--engram-layout packed15 --engram-rows 1179648,1966080` gives **433,692,672 B analytical SD occupancy** and 4,096 B reads/token, versus `slot128` **1,614,807,040 B (REFUSED)**; packed15 extractor timing is **EXTRAPOLATED**, not measured.

Evidence status comes from `codesign/event_sim/heldout_registry.json`. **HELD-OUT-VALIDATED** requires exact case/domain PASS; **EXTRAPOLATED** means a shape/implementation difference or insufficient/mixed physical validation; **ANALYTIC-ONLY** with blank milliseconds means no defensible event schedule; **REFUSED** means the proposed configuration violates the *currently supported model/build or target budget*, with a reason. These labels do not prescribe the owner's ultimate architecture decision.

## Implementation and capacity qualifications (2026-10-22 panel review)

Packed15 is implemented for the opt-in dense ROWS12 path (`50e54122`, builder `--engram-rows12`, ROM/replay `X5V6_ENGRAM_ROWS12=1`). The Lead recorded 50 independent host tests, unchanged default-OFF text, and a ROWS12 ROM build (`dc571417…`). This is source/host-build evidence. Physical packed-row correctness/extraction timing, a provenance-bound trained SD image, and real Engram plus MoE integration remain separate outstanding proofs. The existing dense build does not make the combined MoE timing supported.

Timing validation does **not** certify the capacity estimator. The same dense fast-v3 ROM (`7bbe398a…`) has a manifest estimate of **7,454,880 B** and strict-capture reported high-water of **8,126,704 B**, a **671,824 B underestimate**. The recorded build is in stretch, not strict. Candidate capacity/fit fields remain analytical estimates; reconcile the exact linker map and concurrent allocations before treating them as deployment-fit evidence. Do not add a constant correction to all shapes or infer that a future production layout cannot fit. No forecast or immutable freeze was refitted. Evidence and next checks: `docs/research_notes/2026-10-22_panel_source_corrections_v1.md`.

## Vocabulary what-if (2026-10-23, SIM, EXTRAPOLATED; not a frozen prediction)

`python -m codesign.event_sim.vocab_whatif` writes `results/vocab_whatif_v2.csv` (88 rows: G4-6, F1344/1600, ctrl/fast PI, V = 8,192/12,288/16,384, dense tied head or rank-128 factorised head, head-stage CPU time bracketed fixed..linear; v1 is kept as the superseded earlier output). It scales only the V-dependent token tail (head RSP GEMV, head-stage invalidate/post-handling, logits loop; source `benchmarks/n64/e2e_decoder_v1/e2e_core.c`) through the opt-in `transform` argument of `capacity.run_dense`; the frozen paths are untouched and V = 8,192 is an exact identity (`test_vocab_whatif.py`). No e2e console capture exists at any other vocabulary. Two console probes (`benchmarks/n64/vocab_head_probe`, `benchmarks/n64/factorised_head_probe`) ground the scaling RATIOS only: RSP time is MAC-linear (model 1.0-1.4% high), unpack, logits loop and invalidate are V-linear and do not shrink with a factorised head (v1 wrongly scaled that CPU time by the RSP MAC ratio), and rank-128 requantisation costs 0.141 ms. Probe absolute levels do not transfer (the probe reads the RSP output uncached and issues one RSP command per 64-column group; e2e reads it cached after a hit-invalidate and issues one command), so e2e levels stay the CDB3 calibration. `probe_ratio_check()` and `test_model_ratios_match_console_probe` compare model and probe ratios. The RDRAM columns assume the head stays RDRAM-resident and add the known 671,824 B estimator underestimate as a separate field. The rows say nothing about model quality.

`results/capacity_pareto_first_sweep_v1.csv` was generated 10-22 13:38, before the PI-fast idle-service fix (`4bdbdb88`); its fast-PI rows are 27.6-34.7 ms/token too high for F <= 1600 (control-PI rows unchanged). `results/capacity_dense_refresh_v2.csv` re-runs the same dense rows with the current engine; use it, not v1, for fast-PI numbers.

**Physical grounding of the vocabulary assumptions (2026-10-23 18:50 PDT, MEASURED-PHYS, synthetic LCG weights).** `benchmarks/n64/vocab_head_probe` (ROM sha256 `31b8cc06...`, 9 reps per block, rows 2,048-16,384 at 512 cols, ladder repeated in reverse) shows the RSP head GEMV and the CPU logits loop are linear in rows: vs 8,192, 12,288 rows = x1.4991 (GEMV) / x1.5000 (loop), 16,384 rows = x1.9982 / x1.9998; cache invalidate is affine (x1.465 / x1.931, 0.19 ms at 8K, <0.4 ms at 16K); both 8,192 blocks agree to 0.003%. Absolute GEMV time in the probe (40.5 ms) is 28% above the in-ROM head GEMV (31.6 ms) because the bench dispatches differently, so only the scaling is used; the logits loop reproduces the ROM's (3.28 vs 3.40 ms). The probe's uncached result unpack (8.2 ms at 8K) is not what the ROM does (head-stage CPU 2.5 ms), so the `fixed..linear` bracket on head-stage CPU time stays un-grounded (worth <= 1.3 ms at 12K, <= 2.5 ms at 16K). Raw log and summary: Private `working/vocab_head_probe/run_20261023_1851`. Not measured: other row counts that are not multiples of 64, a real trained head, or the full token schedule at another vocabulary.

## Opt-in Q16 arm viability screening

`PYTHONDONTWRITEBYTECODE=1 python -m codesign.event_sim.arm_pricing_v1` prints the pre-training Q16, Mamba2 hybrid and MoE/Engram table. `price_arm(ArmSpec(...))` returns typed whole-token/RDRAM UNKNOWN ranges, a SIM-TICK synthetic known-work PI/RSP subtotal, ANALYTIC ROM and RAM accounting, provenance and a symbolic head/scan input event DAG. The mode is **default OFF**; it does not change the calibrated decoder, traces, frozen data, or resource scheduler. See `RESULT.md` section "Opt-in Q16 / Mamba2 / MoE arm pricing v1" for evidence, assumptions and required physical gates. Do not treat the subtotal as whole-token latency or the minimum payload as a build-fit result.

## Pinned Falcon-H1 / Monad checkpoint lowering

`python -m codesign.event_sim.checkpoint_tick --markdown` prints per-unit SIM-TICK forecasts for the pinned Falcon-H1 and PleIAs Monad geometries in `checkpoint_geometries.json` at contexts 64 and 256. The event input expands layer-type runs into each layer; D640 PI and physical Falcon telemetry calibrate unit costs. `test_checkpoint_tick.py` covers geometry, KV/state sizes, source labels, held-out error and optimizer deltas. This opt-in path does not modify frozen predictors. Monad and target-context estimates remain extrapolations; see the generated prediction report for evidence labels and limits.

The companion `vocab_head_arms()` / `vocab_head_table_markdown()` covers **all 8K/12K/16K** dense, tied rank-128 and separate-input rank-128 alternatives. The revised MoE common/expert PI DAG forbids loading a selected expert before the router event. Both are opt-in only; see the turn-2 refinement in `RESULT.md`. No physical N64 timing or measured linker footprint is inferred.

The further opt-in `resource_margin_table_markdown()` evaluates both control/fast PI and 1-vs-2 staged-layer memory layouts for the nine candidate arms, showing **conditional** 667/1000-ms residuals and ANALYTIC strict-RAM margins. When a spec requests more stage buffers than physical layers, capacity accounting caps buffers at `layers`. The source-by-source assumptions and explicit UNKNOWN gates are in `RESULT.md` (turn-3 section).

## Multi-position and resident-loop pricing (opt-in)

`python -m codesign.event_sim.multi_position_v1` prints a non-frozen RSP batch-cost sweep for M=1..16 and an ANALYTIC MoE+Engram geometry loop-work table. `--acceptance-probability P` adds a uniform acceptance what-if; Tensor64 acceptance remains unmeasured. `--tick-loop-sweep` runs the read-only A2 MoE + SD8 stand-in event model at R=1..4 with the rank-128 16K output-head transform. The original RSP/loop sweep excludes the 272-byte input-row cost and real Engram timing; it does not claim whole-token deployment latency. See `multiposition_v1/RESULT.md` and the pre-registration at `docs/research_notes/tick_multi_position_preregister_v1.md`.

`--champion-io-sweep` adds ANALYTIC per-verifier PI bytes for the per-layer routed-expert union (with a no-regroup case), the separate 272-byte input row per position, and eight Engram SD sectors per position. Without route IDs it uses an explicitly labeled independent-uniform top-1 expectation. PI service is bytes divided by a stated physical pipeline-rate assumption; SD service multiplies the existing aggregate SD8 stand-in. Neither is a calibrated M-position Tick event or a whole-token latency prediction. Actual route traces, alignment/reloads, coalescing, overlap and real Engram-v2 timing remain unmeasured.

## Production-Q6 RSP event plan

`q6_event_dag_v1.py` expands the exact eight-command 32x512 Q6 A/S/N schedule into CPU submit/flush/wait, RSP dispatch/return, SP-DMA issue/service/completion, Q6 compute, and final output-drain dependencies for M=1/2/4/8. `q6_multiposition_event_plan_v1.json` records symbolic physical-buffer offsets and the nontransferable anchor audit. It is intentionally **NOT_REGISTERABLE**: no command-overlap, direction/size/address DMA service, busy/full completion, or exact Q6 compute costs are assigned. `benchmarks/n64/rsp_multipos_i4_probe/verify_q6_capture.py` rejects runs until both the committed event plan and pre-run prediction are registered and bound to the built ROM/source manifest.

## Conditional resource-choice scheduler

`cpsat_schedule.solve_resource_choices` is an opt-in CP-SAT primitive for
integer-duration DAGs with alternative implementations, separately named
exclusive resources (e.g. CPU, PI, SP DMA, RSP), and RDRAM buffer leases
from issue through last use. PI issue order is solver-selected subject to the
DAG and resource exclusions; alternatives can represent fast PI or execution
units only when their durations and dependencies are supplied. `fixed_bytes`
must exclude every allocation represented by a lease, to avoid double-counting.
The top results differ in implementation choices; different orders with the
same choices are not enumerated. `optimal` applies to each solve; a time-limited
FEASIBLE result is not a proven ranking. Results are SIM-UNVALIDATED and do
not constitute a lean-decoder calibration or a strict-fit proof. The caller
must provide ISR, timing-switch, shared-bus contention and buffer-lifetime
constraints when relevant. No v13 overlapping wall or CPU wait measurement
is treated as exclusive service time.

## Lean G3 ring sensitivity (opt-in, EXTRAPOLATED)

`python -m codesign.event_sim.predict --lean --out /path/out` selects an
**exact**, synthetic/untrained G5×2×R2, Fs704/Fe640 top-1, real SD Engram,
ctx256, 16K rank-128 head and T-75 workload. `--lean-slots 2` selects the
measured two-slot policy; it is not a generic MoE shape switch. Output is a
coarse ring event model, not the general A2 model, and never alters frozen
forecasts. It assigns equal duration to 20 visits and 10 PI-chain jobs,
issues in ring order, and frees a buffer only after its last loop use.

Calibration uses G3_BUSY_CHAIN `/Volumes/NVM/Tensor64-Private/working/
g3_synth_champion_v1/runtime_binding/t75_frozen_lean_busy_run_v3/telemetry.txt`
SHA-256 `178a293cfd85a09b557b0c6ddef5df29284c1292c5c0fbb6a5e527500e701fc1`,
128 exact tokens, and fits the before/after-queue-wait phase position to all
four aggregate bins. **PI-chain-pending is not PI hardware busy and CPU
queue wait is not exclusive RSP service.** A homogeneous-stage fit is only
one of many schedules consistent with the data. The v13 profile in
`benchmarks/n64/g3_champ16k_runtime_v1/SPEED_PROFILE.md` identifies stage
walls and 13,765,338 PI-chain bytes/token, but these overlapping walls are
not added as independent service costs. SP DMA vs RSP busy is unidentified.

The lean 3-slot point is fitted to `t75_frozen_lean_run_v1/summary.json`
SHA `b900a85a340b7669465482741668767b118878ad96f093f7eca1556431e06418`;
its reported ±21.205 ms is the physical within-run token SD, **not model
uncertainty or a confidence interval**. A contention parameter is separately
fit to the difference between v13 `summary5.json` SHA
`df853c91a0936f249899e77b2e007063deae61d2a23665f3716d22c65ab93cd8`
and `g3_sustained_fast_ctx256_run_v1/summary.json` SHA
`ee5f088062cbeb51efa08a8f1f1c422f86f438113edba5a627b61b8602e60a90`.
The lean baseline already uses fast PI (`X5V6_PI_FAST=1`, pinned lean
manifest); applying the v13 coefficient to hypothetical normal-timing
transfers is an **assumption**, not a measured lean timing delta. Fast timing ratio comes from the existing immutable pifast-v2
freeze; timing-switch overhead and changes in SD service are not modeled.

Two-slot held out from fitting: **1226.003 SIM ms/token**, vs **1246.104
MEASURED-PHYS**, error **−20.101 ms (−1.61%)**. A separate low-CPU-work
scenario gives **1312.762 ms**; the 1226.003–1312.762 sensitivity is a
structural what-if, not a calibrated interval. The holdout was known in the
assignment and not independently pre-registered. Do not interpret the
observed match as validation of per-resource service, another context, or a
trained checkpoint. The assumed range allows PI-idle/non-queue-wait time to
be omitted or useful CPU work; other partitions and interactions are possible.

`cpsat_schedule.rank_lean_schedules()` searches a **one-token** relaxed
resource DAG with separately named CPU, PI, SP DMA and RSP, alternate fast
transfers, and buffer leases. Install `ortools` into a Python version supported
by its wheels (e.g. Python 3.13); Tick's ordinary runtime does not need it.
Search timings optimistically allow PI load reordering; there is no verified
router/SD/ISR, inter-token boundary, bus arbitration or timing-switch model.
SP/RSP queue wait is arbitrarily split 50/50 solely to express separate
resources, not a physical attribution. Buffer size is inferred from the
sampled 3-slot/2-slot high-water difference, not an allocation map; even the
observed 46,384 B strict headroom is not a peak-fit proof. Solver optimality
is only for this DAG and implementation assignment; the reported steady
scenario is repriced by the ring model and is not proven globally optimal.
The search's saving sensitivity uses the width of the two-slot structural
scenario as a deliberately rough scale, not a confidence interval or limit;
unknown overheads and correctness constraints can invalidate a saving.

## Prefix prefetch and chunk scheduling what-ifs

`lean_runtime.prefetch_curve()` and `predict --lean --lean-prefetch-bytes N`
model a single extra reusable buffer for a prefix of the next *first-use*
layer load, including across token boundaries; the rest enters its ring slot
only after that slot's previous occupant is retired. Prefix DMA time scales
linearly with bytes, and staging copy, additional issue/interrupt work,
alignment and router readiness are assumed free. The model allows up to one
full 1,378,688-byte slot. Above 46,384 extra bytes in the 3-slot case requires
other live memory to be freed, and neither the sampled high-water nor the
free-space arithmetic proves strict-tier fit. `required_freed_bytes` reports
this assumed minimum, not verified available memory.

The 3-slot model predicts 1031.589 ms/token at each of 0, 46,384, 131,072,
262,144, 524,288 and 1,378,688 extra bytes; **both coarse service scenarios
also give the same point**, not zero real-world uncertainty. The homogeneous
3-slot model already hides all weight-load latency; consequently the measured
323 ms PI-chain-idle window does not translate into modeled savings. That
failure to resolve PI idle vs useful CPU/RSP work is a model limitation, not
proof earlier prefetch cannot help. The same mechanism improves the modeled
2-slot case (1226.003 → 1214.022 ms at 46,384 bytes); no such partial-prefix
physical capture exists. The sensitivity values are only the two assumed
scenarios, not a prediction interval. The earlier ±21.205 ms remains the
observed lean token SD, separate from those scenarios.

`search_lean(extra_prefetch_bytes=N)` adds prefix and remainder PI jobs plus
an exclusive staging-buffer lease to its CP-SAT DAG. It accepts a maximum of
46,384 extra bytes at 3 slots unless `allow_above_strict=True`; that flag
is only a conditional what-if. This is still a **single-token relaxed DAG**:
its prefix decisions can relax real route/SD/ISR ordering, and it does not
prove that the generated schedule is implementable or that its observed
makespan is a steady token period. The separate sequential ring simulator is
what handles the cross-token prefix.

`search_lean_chunk_overlap(stage)` tests three hypothetical eight-chunk
producer/consumer DAGs. It uses physical v13 aggregate stage walls divided
across 20 visits, with RSP producers and CPU consumers, and preserves each
chunk's producer-before-consumer and same-stream ordering. Softmax also waits
for the corresponding key and precedes the matching value. CPU/RSP may
execute concurrently only in the changed chunked backend, never by moving a
consumer before its producer. **These are optimistic RSP/CPU pipeline
what-ifs, not a complete CP-SAT token schedule and not specifically proven
to overlap a PI window.** Whole-stage wall includes waits and overlap, so it
is not independent service; zero-cost chunk submission, output staging,
contention, cache maintenance, numerical ordering and runtime changes are
assumed. Applying the per-visit difference 20 times to the lean point is a
conditional calculation, not validation. `[0, saving]` is only an optimistic
scenario comparison, not a bound: overhead can make the result slower.

Potential memory work to investigate, **not additive free-space claims**:
`benchmarks/n64/g3_champ16k_runtime_v1/README.md` reports older-build
three-slot ring 4,136,064 B, resident head factors 1,089,792 B, Engram fused
projection 264,192 B, raw/converted norms 4,096 B each, 4,096 B SD sector
buffer and 320 B input stage. KV codes at ctx256 total 655,360 B and scales
40,960 B from `e2e_core.h`; halving context would save 348,160 B but abandons
ctx256. Streaming the head or Engram projection, or lifetime-sharing the raw
norms/scratch, requires correctness, transport, alignment and peak-lifetime
validation and may slow execution. The lean manifest has trace buffer omitted
and one-way input row cache; do not count the old 278,528 B trace allocation
as available relief. The old three-logits-snapshot maximum 196,608 B is a
prior-build allocation, not established live in the lean sustained path.

## Rich N64 Perfetto trace (`perfetto_n64`)

Native Perfetto protobuf with one process per source (MEAS-PHYS console capture, SIM-TICK replay, SIM-CPSAT static
schedule, MEAS-PHYS run tokens), unit tracks (VR4300 CPU, RSP, RSP IMEM overlay, PI DMA, SP DMA, RDRAM/RI, SC64 SDRAM/SD, USB),
token > pass > layer > kernel nesting, DMA issue -> DMA -> completion -> consumer flows, and counters (PI queue depth,
PI bytes in flight, DMEM occupancy, ms/token). PI bytes, DMA issue time, layer and overlay id are derived and labelled in args.

```
python3 -m venv /Volumes/NVM/AI_Agent_Runtime/venvs/t64-perfetto && /Volumes/NVM/AI_Agent_Runtime/venvs/t64-perfetto/bin/pip install perfetto protobuf simpy numpy pytest
PY=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-perfetto/bin/python
$PY -m codesign.event_sim.perfetto_n64 --capture /Volumes/NVM/Tensor64-Private/physical-sc64/t64-tick-calib-control-route-v2 \
    --tick --schedule --out /Volumes/NVM/Tensor64-Private/working/perfetto/n64_kv135.pftrace   # .json suffix writes Chrome JSON
$PY -m pytest -q codesign/event_sim/test_perfetto_n64.py
```

Open on the M5: `scp` the file and `open_n64_trace.py` to `m5max:~/Perfetto/`, then run `python3 open_n64_trace.py <file>` there
(from the Mac Pro: `ssh m5max 'cd ~/Perfetto && nohup python3 open_n64_trace.py <file> >serve.log 2>&1 &'`). It serves the file on
127.0.0.1:9001, prints the exact ui.perfetto.dev URL, opens Chrome, and exits 0 after the first completed fetch of the file (preflights
do not count) or 1 after 15 minutes (`--timeout`); approving Chrome's local-network prompt late still works. Nothing is uploaded.
Per-kv SIM: `--kv 135.5|191.5|247.5` builds SIM-TICK from that kv's own `replay_phases(pi_fifo=True, softmax_kv)` token-0 replay
(~1 min per kv, 160k spans; use `--schedule --token127`, not `--tick`) and picks the MEAS window (w0/none/w7). kv191 has no probe
window, so it has no MEAS pass rows; the trace args (`sim_tick_kv`, `meas_window_note`, the `SIM-TICK replay` slice) say so.
Why the UI showed bare track numbers: unit tracks were child TrackDescriptors without a thread, and the packets carried no sequence
flags. Unit tracks are now named threads (`thread_name`) of their process, the first packet carries `SEQ_INCREMENTAL_STATE_CLEARED`, the
rest `SEQ_NEEDS_INCREMENTAL_STATE`, and each process main thread is named. `--token127 [guest_usb.log]` swaps the MEAS-PHYS RSP/PI/CPU
lanes to the G3 token-127 stamps (183 command windows, 27,232 per-group stamps, `token127_perlayer.csv` PI busy); layers are placed
on the per-pass probe timeline (`--window w0..w7`, kv = 135.5 + 16 x window; w7 = kv247, kv191 has no probe window), so both sources start at token start.
The token-127 lanes are the same for every window; only the probe pass timeline and CPU categories change. Per-group stamps are 24-bit raw
values scaled into their command window.

What each track means:
- MEAS-PHYS / SIM-TICK / SIM-CPSAT: measured console, Tick replay (observed-PI-overlap, CPU/cache group prices, CPU-only placement opt-ins stay in the replay inputs), static schedule.
- VR4300 CPU: CPU spans, DMA issue/complete marks; MEAS has per-layer "CPU-only (no PI/RSP)" durations. "VR4300 CPU (probe categories)" is per-pass probe time by category.
- RSP: token > layer > command > group (MEAS) or token > pass > layer-stage > kernel (SIM). RSP IMEM overlay: overlay residency runs.
- PI DMA: cart-bus DMA (MEAS: per-layer PI busy; SIM: per load); SP DMA: DMEM/IMEM transfers; RDRAM/RI and SC64 SDRAM/SD: the memory side of the same PI transfers (bytes prorated); USB: SD/USB stream.
- Token/Pass: token and pass windows. SIM-vs-MEAS: per-layer residual slices and counters (pass/layer residual SIM-MEAS ms, pass walls, CPU-only ms that neither PI nor RSP covers).

`--fpga-profiler FILE.json` is the input hook for SC64 FPGA profiler summary records (b-7bk.16).
# Recurrent-core operation scheduling

`operation_model.py` keeps CPU, RSP, SP-DMA and PI as separate unary
engines and prices RDRAM as piecewise pairwise interactions, not a global
busy bit. The U08 profile is a prior from console experiments. In particular,
a cached CPU phase is not equivalent to an uncached CPU streaming phase.
Absent pair coefficients assume independent progress. No row/bank, exact
triple-contender, VI, or hardware FIFO/arbitration claim is made.

```sh
python3 -m codesign.pipeline.recurrent_hot_loop --trace
python3 -m codesign.event_sim.recurrent_schedule --mode stream --csv /tmp/recurrent-schedule.csv
python3 -m codesign.event_sim.recurrent_schedule --mode resident --loops 8 --head-rows 8192
python3 -m codesign.event_sim.c2k_stamp_holdout /path/to/c2k_phys_chain_20261210.json
```

The candidate lowers each read, compute stripe, fence and cache epilogue,
and reports shared RDRAM overlap. The stamp replay keeps the opaque
submit-to-wait RSP service intact instead of fabricating SP-DMA stamps.
Do not transfer C2K wall agreement to the new physical kernel. Central and
low/high candidate timings are SIM sensitivity, not confidence intervals.
