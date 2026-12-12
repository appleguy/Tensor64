# Tensor64 ML hardware/software co-design stack

This directory implements the standards-based co-design architecture in
docs/ML_CODESIGN_ARCHITECTURE_SYNTHESIS_AND_IMPLEMENTATION_PLAN_2026-10-05.md.

## Start here for the current lane

Use the [project planning loop](../docs/PLANNING_ITERATIONS.md) for the current
queue, and the root [`SPEC.md`](../SPEC.md) for owner-directed priorities.
The current co-design direction includes extending Tick, Tensor64’s event-based
timing simulator, toward processor-pipeline and Reality Signal Processor (RSP)
dual-issue hazard modeling.
The [`event_sim` guide](event_sim/README.md) explains the simulator’s evidence
labels and limits. Its predictions are simulations, not physical-console
measurements.

The ownership boundary is intentionally narrow:

- ONNX owns persisted semantic model meaning. For [L1 R1](../trainer_core/l1/interchange-20261212.md), generate the graph from the shared PyTorch forward and use `event_sim.l1_r1.simulate_onnx` to verify it before pricing. The fast in-process path uses the same typed program embedded in the graph.
- Timeloop owns generated contraction/mapping search artifacts.
- Chakra owns the mapped dependency/resource plan.
- Tensor64 owns stable correlation IDs, physical-layout binding, N64 resource
  topology, calibrated cost models, contention, legal overlap, scheduling,
  uncertainty, and physical telemetry normalization.
- Perfetto owns fine-grained predicted/observed timing.
- Physical N64 + SummerCart64 measurements are authoritative.

Tensor64 does not define a competing semantic graph, contraction language,
execution-DAG serialization, or persistent trace format.

## Phase 0: frozen timing semantics

The current runtime and benchmark infrastructure already distinguishes the
following concepts. New code must preserve these distinctions.

| Existing field/family | Frozen meaning | Must not be interpreted as |
|---|---|---|
| SMOL_STEP.total_ticks | CP0 Count elapsed for the measured decoder step. In Ares logs these are Ares guest Count ticks; on physical captures they are physical-console Count ticks. | A universal wall-clock duration independent of provenance. |
| SMOL_STEP.rom_bytes | Bytes of PI DMA work issued by the Falcon streaming path during the measured step. | Completed bytes at the instant the CPU stopped waiting. |
| SMOL_STEP.dma_ticks | CPU-visible/exposed wait accumulated while slab acquisition blocks for an unarrived ring slot. | Total PI DMA service time. |
| FINE_PI.dma_raw | Sum of PI DMA initiation-to-interrupt intervals for the fine-profile path. | Physical PI timing when the source is Ares. |
| controlled PI_BLOCK / PI_DECODE_SLABS sum_issue_to_observed_done_ticks | Sum of explicit issue-to-observed-completion brackets. | CPU-visible exposed wait. |
| controlled PI exposed_ticks | CPU-visible wait exposed by the tested schedule. | Total transfer service time. |
| controlled PI rsp_submit_to_drain_ticks | CPU-observed interval from RSP submission through final drain for the controlled case. | Pure RSP arithmetic cycles. |
| SMOL_STEP.rsp_ticks | CPU-observed RSP/GEMV submit-through-wait latency accumulated by the decoder; includes queue/DMA/observation overhead. | An isolated RSP hardware cycle counter. |
| epilogue_ticks / cpu_epilogue_ticks | CPU interval for the projection epilogue represented by that benchmark. | An independently additive wall-time component. |
| Stage-5 wall_ticks | End-to-end interval around the composed archetype case. | Sum of PI + RSP + CPU component timers. |
| MAPPED_EVENT / COST_PRIMITIVE trace_start_ticks / trace_end_ticks | Exact event interval offsets within the run-relative trace epoch; raw CP0 start/end counters are retained beside them. | A value inferred from duration bounds, event order, or approximate timestamps. |
| MAPPED_EVENT / COST_PRIMITIVE trace_uncertainty_ticks | Explicit uncertainty bound for the recorded event interval, when supplied. | Zero uncertainty when the field is absent. |
| Stage-5 pi_lower_ticks / pi_upper_ticks | Lower/upper issue-to-completion brackets accumulated by the archetype PI helper. | Exposed wait. |
| SMOL_PREFILL_HEAD.head_ticks / SMOL_STEP_SPLIT.fwd,head | Separately emitted head and forward/head intervals. | A reason to replace the recorded total wall interval. |
| FINE_PI.wait | Accumulated CPU-visible blocked wait while acquiring streamed slabs. | Total PI DMA service. |
| FINE_PI.dma_raw / PI_ROOFLINE*.dma_ticks | Sum of per-transfer PI issue-to-IRQ intervals. | One continuous wall interval or CPU-exposed wait. |
| PI_ROOFLINE*.bytes_issued/completed/consumed/discarded | Distinct PI ring lifecycle byte counts. | Interchangeable byte totals. |
| PI_ROOFLINE*.idle_ticks | Gap from a previous PI IRQ to a later issue observed by the ring. | A general idle-time or no-pending-work counter. |
| FINE_EPI, FINE_MAMBA, FINE_ATTN buckets | Source-reported fine profile components, retained individually. | Independently additive pieces of wall time. |
| Ares guest CP0 ticks | Emulator guest-counter observations. | Physical N64 timing or a calibrated physical estimate. |
| physical CP0 ticks | Counter observations on the identified physical console/profile. | Ares guest timing. |

Two invariants are executable policy:

1. Never calculate PI service throughput as issued bytes divided by
   CPU-visible/exposed PI blocking time.
2. Never require component timers to sum to wall time. PI, CPU, RSP and SP work
   may overlap.

tensor64_codesign.telemetry.pi_service_rate_decimal_mb_s() enforces the first
invariant by rejecting records that contain only exposed-wait timing.

`tensor64_codesign.evidence` ingests existing tagged telemetry and positional
PI records into JSONL measurement records. It requires an explicit source
kind, HardwareProfile manifest, and capture state, keeps Ares and physical
clock domains separate, and carries run/profile/calibration provenance and
raw fields forward. The measurement-record contract is
`schemas/measurement_record.schema.json`. It retains wall time, issued bytes,
issue-to-observed-completion brackets, exposed wait, observed RSP interval,
CPU epilogue, and overlap fields independently. It does not calculate a
component sum or infer PI service from exposed wait.

Example for an archived physical capture (no cartridge interaction):

```sh
PYTHONPATH=codesign python3 -m tensor64_codesign.evidence \
  --telemetry benchmarks/n64/results/physical-sc64/<capture>/telemetry.txt \
  --metadata benchmarks/n64/results/physical-sc64/<capture>/metadata.json \
  --profile-manifest codesign/configs/hardware/physical-safe-template.json \
  --source-kind physical --capture-state complete \
  --output eval_outputs/physical-measurements.jsonl
```

For a partial checkpoint, pass `--capture-state partial`; extraction success
does not promote a partial benchmark run to complete evidence.
Pass `--lineage path/to/ids.json` when a capture can be tied to stable
`model_revision_id`, `semantic_op_id`, `layout_id`, `candidate_id`,
`mapping_id`, `kernel_id`, or `plan_node_id` values. Stable IDs printed on an
individual telemetry row are validated and carried onto that row automatically.
Missing lineage remains missing; ROM or capture hashes are not substituted for
semantic model or layout identity.

### Existing evidence reused by this stack

Phase 0 deliberately consumes rather than replaces:

- benchmarks/n64/falcon_decoder.c: decoder wall/component/PI-ring telemetry.
- benchmarks/n64/hardware_telemetry.c: T64HW02 physical-capture transport,
  controlled PI issue-to-completion measurements, overlap fields and hardware
  register capture.
- benchmarks/n64/extract_hardware_telemetry.py: validated T64HW02 extraction.
- benchmarks/n64/pi_calibration.c: PI calibration/frontier/watchdog machinery.
- benchmarks/n64/layer_archetype_probe.c: Stage-5 composed archetype wall,
  PI bracket, RSP, CPU and footprint records.
- docs/ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md: authoritative
  Ares-versus-physical evidence limits.
- docs/PHYSICAL_N64_BENCHMARK_LADDER.md: staged physical benchmark ladder.

Physical-console capture bundles are kept under
`benchmarks/n64/results/physical-sc64/`. They retain the raw SRAM image,
validated extraction status, SC64 metadata, and host provenance. Partial and
salvage-only captures remain explicitly distinguished from validated complete
payloads, and physical measurements are kept separate from Ares observations.

## Stable identifiers

codesign/tensor64_codesign/ids.py defines one deterministic ID algorithm for:

- model
- model_revision
- semantic_op
- tensor
- layout
- kernel
- candidate
- mapping
- plan
- plan_node
- hardware_profile
- calibration_revision
- run

The serialized form is t64:<kind>:v1:<24 hex chars>. The digest is SHA-256 over
canonical JSON containing the kind and explicit identity components. IDs must
not depend on timestamps, random UUIDs, process state, or local filesystem
metadata. A caller chooses components that identify the artifact at the layer
where it is created; later layers carry the ID forward unchanged.

Examples of intended lineage:

ONNX semantic op -> Timeloop mapping -> candidate -> Chakra plan nodes ->
predicted/observed trace events.

model_revision and hardware_profile_id remain independent: the same model can
be evaluated on multiple physical and emulator profiles without changing its
semantic identity.

## Tensor64-owned schemas

schemas/resource_manifest.schema.json describes only N64/SC64 resources,
configuration dimensions, contention groups and calibration references. The
minimum resource IDs are cpu, rsp, rdram, rsp_dmem, rsp_imem, sp_dma, pi_dma
and cartridge.

schemas/layout_overlay.schema.json binds an ONNX tensor ID to deployed storage:
pack identity/hash, byte range, physical quantization representation, group
size and slab/packing geometry. It intentionally does not restate semantic
operator shape or create a Tensor64 semantic tensor type.

The dependency-free validation code in tensor64_codesign/manifests.py checks
the invariants required before external JSON-Schema tooling is installed.
Phase 0 itself has no new Python package requirement. The optional Phase-1
vertical slice in `tensor64_codesign/onnx_projection.py` requires NumPy, ONNX,
and `jsonschema`; the manifest and telemetry validators remain dependency-free.
Install the optional dependencies with
`python3 -m pip install numpy onnx jsonschema`. To validate and inspect the
exact deployed projection without a compiler or mapping tool, run:

```sh
PYTHONPATH=codesign python3 -m tensor64_codesign.onnx_projection validate \
  --pack data/falcon-h1-tiny-90m-g64.t64f
```

To persist the ONNX semantic workload and separate physical layout overlay:

```sh
PYTHONPATH=codesign python3 -c 'from tensor64_codesign.onnx_projection import write_layout_overlay, write_projection_model; pack="data/falcon-h1-tiny-90m-g64.t64f"; write_projection_model(pack, "eval_outputs/falcon-gate-projection.onnx"); write_layout_overlay(pack, "eval_outputs/falcon-gate-layout.json")'
```

Then inspect the persisted artifacts with:

```sh
PYTHONPATH=codesign python3 -m tensor64_codesign.onnx_projection inspect \
  --model eval_outputs/falcon-gate-projection.onnx \
  --layout eval_outputs/falcon-gate-layout.json \
  --pack data/falcon-h1-tiny-90m-g64.t64f
```

The inspector checks the ONNX graph and metadata, exact shapes and quantization
semantics, stable IDs, the full layout-overlay JSON Schema, pack hash and byte
range, and physical code/metadata byte accounting.

## Hardware profile separation

configs/hardware/physical-safe-template.json and
configs/hardware/ares-v148-template.json are distinct profiles and have
distinct stable IDs/calibration revisions.

The physical template deliberately leaves runtime PI/RI register values
unbound until a capture records them. It does not claim a physical calibration.
The Ares template is explicitly emulator-only. A capture using alternate PI or
RI/RDRAM settings must bind a different versioned profile dimension rather
than mutating a global constant.

## Phase 2: Timeloop v4 projection mapping inputs

`tensor64_codesign.timeloop_adapter` extracts the real layer-0 gate projection
contraction and writes Timeloop v4 problem, architecture, mapper, mapspace, and
per-candidate constraint files. The command also writes a Tensor64 manifest with
stable mapping/candidate IDs and an independent byte/resource ledger:

```sh
scripts/check_upstream_main_only.sh
PYTHONPATH=codesign python3 -m tensor64_codesign.timeloop_adapter \
  --pack data/falcon-h1-tiny-90m-g64.t64f \
  --output-dir codesign/results/falcon-gate-timeloop \
  --rsp-elf /path/to/BUILD_DIR/rsp/rsp_gemv_i4v.elf \
  --run-search
```

The Timeloop problem uses `O × G × P × L`: each 16-bit packed weight word holds
four uint4 codes, and `P × L` remains the exact 64-value group reduction. Its
two int16 output planes describe the RSP's low/high halves for each int32 group
dot. BF16 scale/bias metadata, dynamic activation quantization, group sums, the
CPU affine epilogue, PI service, contention, and physical timing remain outside
this contraction problem and are preserved in the Tensor64 manifest.

The adapter checks exact T64F code/metadata bytes, contraction operation count,
a projection RDRAM working set against the resource manifest, and the current
vector kernel's 2,624-byte default DMEM allocation against its 4 KiB capacity.
It emits five legal row-command schedules (32, 64, 128, 256, and full-slab
rows) with stable IDs and transfer-byte counts. The fixed 32-row RSP microtile
and full outer contraction are the Timeloop architecture; larger command
batching is Tensor64 scheduler metadata because it has no separate storage or
compute resource in the hardware hierarchy.

`--rsp-elf` measures allocated executable and data sections from the linked
RSP microcode ELF and checks both against the 4 KiB IMEM/DMEM capacities. The
search uses the pinned ARM64 Timeloop v4 image
`timeloopaccelergy/timeloop-accelergy-pytorch@sha256:3ecdd68237d34855d2046a551aada00a8a1c0452e5136b62c206113e66647863`.
Timeloop v4 requires global cycle and technology fields for Accelergy; this
mapping-only architecture uses `global_cycle_seconds=1e-9` and
`technology=-1` to request dummy Accelergy values. The selected objective is
last-level accesses. The bundle records the image and input hashes, verifies
Timeloop's operation count, unique RDRAM dataspace footprints, and effective
DMEM use, and labels the reported analytical cycles and dummy energy as
nonphysical. Timeloop output is not used as an N64 timing estimate.

The exact RSP ELF supplied to the command is part of the mapping bundle's
provenance. The local Falcon calibration build measured 0xC78 (3,192) bytes of
allocated RSP instructions and 0xC60 (3,168) bytes of allocated RSP data,
including RSP queue/overlay overhead; both fit their 4 KiB memories. This does
not qualify physical timing. Physical schema-17 cost primitives and later
mapped-candidate captures remain the timing evidence for the scheduler.

The files follow the Timeloop v4 [problem](https://timeloop.csail.mit.edu/v4/input-formats/problem),
[architecture](https://timeloop.csail.mit.edu/v4/input-formats/design/architecture),
[constraints](https://timeloop.csail.mit.edu/v4/input-formats/design/constraints),
[mapper](https://timeloop.csail.mit.edu/v4/input-formats/mapper), and
[mapspace](https://timeloop.csail.mit.edu/v4/input-formats/mapspace) formats.

## Phase 3: Chakra mapped execution plan

`tensor64_codesign.chakra_plan` turns each legal row-command candidate in the
mapping bundle into a Chakra Execution Trace protobuf plus a Tensor64 JSON plan
and readable text dump:

```sh
scripts/check_upstream_main_only.sh
PYTHONPATH=codesign python3 -m tensor64_codesign.chakra_plan \
  --mapping-bundle codesign/results/falcon-gate-timeloop \
  --output-dir codesign/results/falcon-gate-chakra
```

The plan follows the checked-in RSP kernel: one PI slab fetch; CPU activation
quantization and group sums; one activation SP DMA per RSP command; 32-row
weight SP DMAs; RSP group-dot chunks; group-dot SP DMAs back to RDRAM; an RSP
completion/cache-invalidation node; and the CPU affine epilogue. Dependencies
describe the kernel's ping-pong weight prefetch, SP DMA serialization, and
DMEM buffer reuse so a later scheduler can model legal overlap. Contention group
IDs come from the selected resource manifest and are validated against each
node's owning resource. Scratch sizes and resident-row geometry come from the
inspected kernel record in the mapping manifest and are checked against tensor shapes before plan generation. The
active single-vector path uses one activation and one output DMEM buffer plus
two weight buffers; the 2,624-byte source reservation is charged against the
4 KiB DMEM limit, or the measured linked ELF data footprint when that ELF is
bound to the mapping bundle. The plan validator recomputes stable plan and node
IDs and checks command/chunk coverage and workload-level traffic.

The first real Falcon gate-projection bundle is preserved in
`codesign/results/falcon-gate-chakra/`. It contains five standard Chakra
protobuf plans, Tensor64 JSON plans, and readable dumps, with 588–772 nodes per
candidate. The plans carry the measured linked ELF footprint (3,168 bytes of
allocated DMEM data and 3,192 bytes of allocated IMEM instructions), preserve
stable candidate/mapping/plan-node identities, and contain no timing. This
completes the Phase-3 mapped-plan vertical slice for this projection; it does
not claim calibrated physical prediction or physical candidate correlation.

The protobuf uses the MLCommons Chakra schema snapshot under
`tensor64_codesign/chakra_proto/`, pinned to upstream commit
`9ff3e3e2f276b4c0554a83f8747bf00b2786fa85`. The Python protobuf runtime is
required to write/read the `.et` file. Chakra node start/duration fields remain
zero and the Tensor64 plan reports no timing. Current candidate plans also
carry whether a Timeloop search actually ran; generated constraints alone are
not reported as search results.

## Phase 4: physical cost calibration and scheduler status

`tensor64_codesign.calibration` reads normalized measurement JSONL and fits
only `T64BENCH/COST_PRIMITIVE` records. It preserves optional model, layout,
candidate, mapping, plan-node, run, kernel, hardware-profile, and calibration
revision identities. A fit sample must be a complete physical-console CP0
observation, use a runtime-captured hardware profile, and carry the expected
event feature and duration semantics. Ares records, partial captures, and
composed `LAYER_ARCHETYPE` timings do not become primitive fit samples; excluded
record tags and counts remain in the calibration artifact.

For the accepted schema-17 rev4 scoped capture set, `tensor64_codesign.rev4_evidence` rebuilds all five normalized scope files through the existing evidence adapter and then validates the exact 255-row union. The accepted capture paths live in `configs/evidence/rev4-accepted-scopes.json`; missing scopes, wrong event counts, duplicate stable samples, mixed profile IDs, mixed calibration revisions, or reused run IDs fail closed.

```sh
PYTHONPATH=codesign python3 -m tensor64_codesign.rev4_evidence \
  --output-dir codesign/results/rev4-scoped-u03/evidence
```

`tensor64_codesign.profile_binding` converts the unbound physical resource
template into a machine-readable runtime-bound manifest. It requires one exact
run ID, complete physical records normalized from that template, matching
calibration revision, and consistent runtime PI/RDRAM, CPU, and Count identity.
It copies no timing values into the resource manifest and leaves architecture
capacities owned by the original template. The structured capture provenance
retains the run ID and capture hashes.

```sh
PYTHONPATH=codesign python3 -m tensor64_codesign.profile_binding \
  --template codesign/configs/hardware/physical-safe-template.json \
  --measurements eval_outputs/physical-measurements.jsonl \
  --run-id t64:run:v1:<24-lowercase-hex-digits> \
  --output eval_outputs/physical-resource-manifest.json
```

After the physical resource manifest is runtime-bound, an accepted external
CP0 Count calibration may be attached with a separate clock-binding artifact.
This deliberately does not rewrite normalized measurement records or their
hardware-profile IDs. The binding requires the calibration's schema-19 control
telemetry to match the bound profile's CP0 PRId, CP1 FCR0, PI registers, and RI
registers, and requires the host calibration quality gate to accept the fit for
seconds conversion.

Example sequence:

```sh
python3 scripts/sc64_live.py count-calibrate \
  --identity-telemetry eval_outputs/count-control/telemetry.txt \
  --duration 20 --samples 9 --allow-pi-abort \
  --output eval_outputs/count-calibration.json

PYTHONPATH=codesign python3 -m tensor64_codesign.count_clock_binding \
  --resource-manifest eval_outputs/physical-resource-manifest.json \
  --calibration eval_outputs/count-calibration.json \
  --output eval_outputs/count-clock-binding.json
```

The resulting `tensor64.count_clock_binding.v1` artifact names both the runtime-
bound hardware profile and the stable Count calibration ID, carries the fitted
ticks/second estimate plus conservative lower/upper bounds, and is the explicit
authorization for converting raw Count intervals to seconds. A rejected or
identity-mismatched calibration remains archival evidence only.

```sh
PYTHONPATH=codesign python3 -m tensor64_codesign.calibration \
  --plan eval_outputs/falcon-gate-runtime-chakra/<candidate-id>/plan.json \
  --records eval_outputs/physical-measurements.jsonl \
  --output eval_outputs/falcon-gate-calibration.json
```

For scoped physical captures, repeat `--records <normalized.jsonl>` once per
accepted scope. Calibration validates the resulting union as one evidence set
and still rejects mixed hardware profiles, calibration revisions, duplicate
stable primitive samples, or incompatible work boundaries. The accepted rev4
workflow normally uses the stricter `rev4_evidence` union artifact above.

```sh
PYTHONPATH=codesign python3 -m tensor64_codesign.scheduler \
  --plan eval_outputs/falcon-gate-runtime-chakra/<candidate-id>/plan.json \
  --calibration eval_outputs/falcon-gate-calibration.json \
  --output eval_outputs/falcon-gate-prediction.json
```

The accepted schema-17 rev4 union contains 255 direct observations across five
physical run IDs on one canonical runtime hardware profile. Its current
first-pass calibration fits seven of the eight primitive event kinds. PI and
SP-DMA use alignment-aware monotone piecewise transfer surfaces, and every
PI/SP transfer point required by the five current Falcon projection plans is
directly measured, including the 221,184-byte PI slab. The sole missing model
is compute-only `RSP_GEMV_CHUNK`: the 15 accepted rev4 RSP command rows include
internal SP DMA and are correctly retained but excluded from the plan's
`rsp_vector_dot_compute_only` fit.

The scheduler consumes measured pairwise contention policy where available and
falls back conservatively for unmeasured interference. Candidate comparison is
therefore still gated on the remaining compute-only RSP evidence and missing
contention evidence such as CPU↔PI rather than on transfer-domain extrapolation.

## Phase 5: Perfetto traces and exact physical correlation

`tensor64_codesign.perfetto` exports a scheduler prediction and optional
normalized observations to Perfetto-openable Chrome Trace Event JSON. It creates
separate prediction, physical-run, and Ares-run processes, with CPU/RSP/PI/SP
resource tracks, resource occupancy counters, and data/control dependency
flows. Stable workload, mapping, plan-node, profile, calibration, and run IDs
are trace annotations.

```sh
PYTHONPATH=codesign python3 -m tensor64_codesign.perfetto \
  --plan eval_outputs/falcon-gate-chakra/<candidate-id>/plan.json \
  --prediction eval_outputs/falcon-gate-prediction.json \
  --records eval_outputs/physical-measurements.jsonl \
  --output eval_outputs/falcon-gate.perfetto.json
```

The trace uses the standard Chrome JSON event format accepted by the Perfetto
UI and Trace Processor ([format and importer behavior](https://perfetto.dev/docs/getting-started/other-formats)).
Its `ts`/`dur` values are microseconds rounded to 1 ns display precision;
exact predicted CP0-equivalent ticks and measured raw CP0 counters remain in
event arguments. Prediction events are tagged `ANALYTICAL_PREDICTION`, physical
events `PHYSICAL_MEASUREMENT`, and Ares events `EMULATOR_OBSERVATION`.

An observed candidate event should be emitted as a `T64BENCH/MAPPED_EVENT`
record and carries the stable `plan_node_id` plus full
model/operator/layout/candidate/mapping/kernel lineage. It also needs exact
`trace_start_ticks` and `trace_end_ticks` offsets from the candidate-run trace
epoch plus `raw_start_counter` and `raw_end_counter`. The normalized offsets
establish relative placement; the original counter readings remain attached.
Direct isolated `COST_PRIMITIVE` rows remain calibration evidence and are not
treated as a mapped-candidate run. A physical observation must use the same
runtime-bound hardware profile and calibration revision as the prediction.
Ares profile IDs stay separate. Rows without `plan_node_id` are counted and
left out of the overlay; a row with a plan-node ID but no explicit timing
interval is rejected. The exporter never joins by event name or approximate
timestamp.

The target benchmark must emit these fields outside timed-window formatting
and logging work. Existing aggregate timing records without plan-node identity
remain valid evidence, but cannot be placed onto mapped-plan tracks by
guesswork.

## Tests

Run:

    PYTHONPATH=codesign python3 -m unittest discover -s codesign/tests -v

The tests cover stable-ID determinism, manifest invariants, layout accounting,
Ares/physical profile separation, telemetry timing semantics, projection
round-tripping, Timeloop candidate accounting, Chakra protobuf round-tripping,
plan DAG/resource/buffer validation, direct-primitive calibration provenance,
provisional scheduling/ranking, the prohibition on bytes/exposed-wait PI
throughput, and Perfetto export/correlation by stable plan-node identity.
