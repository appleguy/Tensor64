#!/usr/bin/env python3
"""Render the task report from the saved, completed HOST result set."""
from pathlib import Path
import hashlib
import json
import subprocess

H=Path(__file__).resolve().parent
summary=json.loads((H/'results/summary.json').read_text())
rows=json.loads((H/'results/report_table.json').read_text())
ledger=json.loads((H/'unpriced_ledger.json').read_text())
sources=json.loads((H/'source_manifest.json').read_text())
lanes=json.loads((H/'consumed_lanes.json').read_text())
assert len(summary['cases'])==48
assert all(c['replay']['status']=='PASS' for c in summary['cases'])
assert all(t['status']=='PASS' for t in summary['adversarial_tests'])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
table='\n'.join(f"| {r['context']} | {r['m']} | {r['expert_union_count']} | {r['optimistic_pi_payload_bytes']:,} | {r['executable_pi_bytes']:,} | {r['sd_bytes']:,} | {r['fixture_arena_peak_bytes']:,} |"
                for r in rows)
minpeak=min(r['fixture_arena_peak_bytes'] for r in rows)
maxpeak=max(r['fixture_arena_peak_bytes'] for r in rows)
totalchecks=sum(c['replay']['logical_read_crc_comparisons'] for c in summary['cases'])
current=subprocess.check_output(['git','-C',str(H.parent),'rev-parse','HEAD'],text=True).strip()
text=f'''# N2 candidate shadow-decoder schedule

Report for [SCO-174](/SCO/issues/SCO-174), under [SCO-127](/SCO/issues/SCO-127),
using the [SCO-157 audit](/SCO/issues/SCO-157#document-report).
**HOST / ANALYTIC / UNCLEAN. Candidate timing: INDETERMINATE.**

## Plain-language handoff

This host-only fixture turns one proposed generation step into an event and byte
trace. It covers input fetch, attention and key/value (KV) state, shared and expert
work, router readiness, memory transfers, Engram requests, draft/verify/repair,
state commit, rendering, and engine drains. HOST means it ran on the host; ANALYTIC
means byte or resource arithmetic rather than a measured duration; UNCLEAN means
the remaining gaps listed below prevent a clean-data or deployment claim. PHYS
means original-console evidence, EMU means emulator output, and SIM means a
simulator result. None of those three was produced by this task.

N64 means Nintendo 64. PI is its Parallel Interface; RCP means Reality
Co-Processor; SP is the RCP's Signal Processor, whose vector unit is called the
RSP. RDRAM means Rambus dynamic random-access memory, the console's main memory.
CRC means cyclic redundancy check, used
here to compare synthetic bytes. M counts positions in a
fixture step, including its anchor. ROM is the read-only game image; CPU is the
central processing unit; SD is the Secure Digital card interface; SC64 means
SummerCart64. N1 names the packed numerical-ABI lane and N6 the candidate
asset-map lane. Q6 is the project's label for its packed-weight path; its
production layout is still unbound. Engram is the candidate's hash-addressed
lookup-memory path; its exact hashes, table layout and transport remain
unresolved. KV means key/value, RoPE means rotary positional embedding, FFN means
feed-forward network, SwiGLU the candidate's gated feed-forward activation, and
INT4 four-bit integer weight codes. DMEM means the RSP's data memory. VI means
Video Interface, RSPQ the RSP command queue, and ELF the executable and linker
output format. SHA-256 names the 256-bit Secure Hash Algorithm used for file
identity.
The candidate notation d=512, G=5, P=2 and R=2 means hidden width 512, five
groups, two physical layers, and two loops; F640 and shared-704 are the expert
and shared feed-forward widths. Q15 is the N1 diagnostic fixed-point path, whose
exact contract is in that lane's report. A2, P3p, SOL11 and Tick are identifiers
of prior experiment/model records, not measurements of this fixture.

All 48 fixture replays and 13 adverse checks pass, and the nested DMA and matrix
expansion conserves the declared bytes and matrix work. These checks establish
the fixture's byte and lifetime bookkeeping only. They do not run trained weights,
produce real text, prove that the complete model fits memory, or show N64 speed.
Every candidate event duration is UNPRICED, so whole-candidate timing remains
INDETERMINATE. The unchanged additive context-256 memory scenario exceeds the
strict budget by 369,136 bytes; this rejects that scenario, not every possible
allocation strategy. The implementation packet names the missing pieces for a
later Lead-only build and was not executed.

This plain-language summary and the artifact pointers below are ready for filing
in the Tensor64 section of the large language model (LLM) Wiki.

## Manually loaded references

Manually read in this run: `n64-corpus-navigation`, `n64-platform-overview`,
`n64-reference-research`, `n64-reference`, `n64-corpus-retrieval`,
`tensor64-codesign`, `n64-pi-dma-analysis`, `n64-rdram-and-ri`,
`n64-rsp-and-sp-dma`, `n64-cache-and-dma-coherency`,
`n64-vr4300-cache-management`, `n64-cartridge-streaming-engram`,
`n64-summercart64`, `n64-emulator-source-analysis`, and
`n64-physical-measurement`. Also read `MANUAL_LOADING.md`, the shared evidence
contract, skills router and ramp-up index, and the corpus `AGENTS.md`, `README.md`,
research map, index, coverage and unanswered questions. All selected file paths
were readable.

Intentionally skipped: `z-agent-tensor64-hil` (hardware-in-the-loop) because this HOST-only task did not
plan or perform physical-console work; `n64-benchmark-rom`, `n64-test-rom-source-analysis`,
`n64-libdragon-development`, and `tensor64-build-ares` because no ROM, emulator or
target build was made; `n64-rsp-ternary-simd` because the fixture has no ternary
kernel. Other catalog modules were outside this task's scope.

The complete generation-step **byte/dependency fixture** is executable and passes
its lifetime/CRC checks. It does not establish a causal numerical model trace,
a strict candidate memory fit, trained-model correctness, actual text output or
physical throughput. Every candidate duration is UNPRICED. The earlier near-one-
second stand-ins cannot be substituted for this schedule.

The main new discriminator is the expert staging policy: one staging bank cannot
retain both physical layers' experts through the group's two loops. This concrete
schedule reloads each layer's distinct expert union on the second loop. At M=1,
that raises PI demand from the optimistic **14,795,024 B** to **19,748,624 B**.
The extra **4,953,600 B** is explicit reload traffic, before a production scheduling
optimization or a larger expert cache is justified. This is an ANALYTIC byte
result, not a physical speed result or a proof that every possible schedule needs
the same reloads.

## Artifacts and source binding

All writes are in `/Volumes/NVM/Paperclip/workspaces/tensor64/novel_n2_shadow_decoder/`.
Canonical source was read, never modified. Other agents' files, staging and sessions
were preserved. `source_manifest.json` pins {len(sources['sources'])} input files by
exact byte SHA-256 at the recorded snapshot; canonical HEAD there was
`{sources['canonical_head']}`. Content hashes take precedence over a concurrently
moving HEAD. Corpus navigation used native read-only Desktop Commander access;
the manifest explicitly does not invent byte digests or primary-source revisions
for text-only native responses.

- `shadow_decoder.py`: runnable graph builder, immutable-producer CRC oracle,
  finite arena replay, partial-order ownership checker, microtrace expansion and
  fail-closed wall model.
- `graphs.zip`: {len(rows)*2} all-accept JSON graphs (fixed/causal fixtures, M=1/2/4/8,
  context 128/256), exact graph SHA manifest and one expanded microtrace example.
- `results/summary.json`: all 48 replay cases, 13 adverse/boundary checks, bytes,
  fixture denominators, conditional sensitivities and null actual-output timing.
- `unpriced_ledger.json`: {ledger['coverage']['event_kinds']} event kinds;
  {ledger['coverage']['events']:,} event instances and
  {ledger['coverage']['expanded_micro_nodes_checked']:,} expanded nested nodes;
  byte/MAC totals conserved, every kind covered and ranked by decision impact
  (JUDGMENT, not latency).
- `candidate_geometry.json`, `consumed_lanes.json`, `source_manifest.json`:
  architecture assumptions and read-only N1/N6 intake.
- `implementation_packet.md`: exact missing-build-component list and a
  **NONEXECUTED**, separately authorized Lead-only follow-up.
- `README.md`, `replay.log`, `pin.log`: commands, semantics and raw HOST results.
  `attempt01_replay.log` preserves the earlier 48-case pass before stronger
  reservation fences and microtrace checks. `attempt02_replay.log` preserves the
  next 48-case pass; `attempt03_replay.log` is interrupted to add explicit query
  RoPE and head-rank quantization. Only `replay.log` is the final sweep.

Implementation checkpoint: `ee2eb8b` (only owned paths; Paperclip coauthor).
Workspace HEAD when this report was rendered: `{current}`; unrelated concurrent
commits are not N2 changes. Final packaging commit is linked in the completion
record. Core hashes:

| Artifact | SHA-256 |
|---|---|
| shadow_decoder.py | `{sha(H/'shadow_decoder.py')}` |
| graphs.zip | `{sha(H/'graphs.zip')}` |
| results/summary.json | `{sha(H/'results/summary.json')}` |
| source_manifest.json | `{sha(H/'source_manifest.json')}` |
| unpriced_ledger.json | `{sha(H/'unpriced_ledger.json')}` |

## Declared candidate and executable order

The pinned source is d=512, 5 groups × 2 physical layers × 2 loops, shared FFN
704, top-1 of ten F640 experts, previous-token early routing, loop-shared K/V,
16,384 untied input rows and rank-128 output factors. `engram_v2` activates v2;
`use_engram=false` disables the legacy module and is required by the source.
The strict ledger's expectation that this legacy flag should be true is not a
candidate Engram-off finding. The model config's max sequence length is 512;
this experiment explicitly selects runtime contexts 128 and 256.

The graph includes transaction snapshot and bounded draft; 272-byte input-row PI
fetch/decode; eight Engram hash requests/sectors per position; step embedding;
attention/FFN norms; Q/K/V and output projections; query/key RoPE; private provisional KV
and causal reads; attention scores/softmax/context; shared gate/up, SwiGLU and
down; early route source and top-1 readiness; expert fetch/gather/compute;
Engram fused K/V projection, gate and residual; final norm; head A and all 64
head-B vocabulary blocks with explicit head-A-to-B rank requantization; argmax;
prefix verification, repair, KV/state commit;
fixture token-ID rendering and all-engine drain. Each event declares bytes,
logical producers/readers, owner, resources, dependencies and completion fence.

Both core layers stay resident through a group. A single 495,360-byte expert
staging region is reserved before cache preparation/PI issue and is released
only after every consumer completes. Each route union is grouped **within one
layer and loop**; it is fetched again on the next loop. Weight views are
materialized copies, charged in full for RDRAM traffic and memory. The baseline
uses conservative synchronous matrix execution and does not claim optimized
CPU/PI/RSP overlap. Such an optimization must preserve this dependency/byte trace.

Matrix nodes expose an executable 32×64 tile loop: 1,032 packed weight bytes,
128 activation bytes per position per tile, metadata per 32 output rows and
128 output bytes per position after the input groups. At M=8 the declared DMEM
layout is 3,400 B, below its 4 KiB fixture limit. Every node charges a conservative
4,096-byte synthetic overlay transfer; actual linked code is absent. The nested
expansion conserves every SP/PI byte and matrix MAC. These packing, scale and
DMEM choices are fixture conventions pending N1/export agreement, not production
Q6 ABI evidence. Symbolic PI segments are capped at 16 KiB and split at 64 KiB;
the **absolute** split remains unbound until N6 provides actual asset addresses.

The fixed-route trace supplies IDs externally and is expressly not causal model
evidence. The causal-canary trace derives position p's route from the previous
position's first shared-resident output (p=0 uses prior committed early state).
No current/future expert result is used to make that source ready. Per-layer
routes and loop-zero K/V are reused on loop one. Batch matrix fixture lanes do
not consume another position's activation. Neither trace runs the trained model.

M means M target input positions: one anchor and M-1 draft IDs. Acceptance can
emit at most M fixture outputs, including the correction/bonus. Repair discards
the unaccepted KV suffix, commits only retained input rows, and leaves the
correction/bonus as the **pending next input**. No eager correction forward is
charged because this convention does not execute one. A future eager-repair
policy must add its entire target forward and bytes. The fixture checks ownership,
not production state equality after rollback; N4 owns that numerical proof.

## Replay results and byte demand

**48/48 HOST cases PASS**: two contexts × four widths × two route modes × three
acceptance fixtures. M=1 has no draft to reject, so its three acceptance labels
collapse to the same zero-draft case. There are **{totalchecks:,} logical-read CRC
comparisons** across the sweep. The 13 adverse/boundary tests pass by detecting
live overwrite, unavailable route, future KV, wrong expected CRC and a payload
bit flip, and by checking interval unions, PI boundaries, unknown-cost behavior,
domain-qualified kill rules, immutable expert reloads, expanded microtrace byte/
MAC conservation, independent batch lanes and CRC tails.

The packaging validator additionally expands every graph's nested PI/SP matrix
body at every width: {ledger['coverage']['expanded_micro_nodes_checked']:,} micro-
events checked for byte/MAC conservation, with disjoint in-bounds DMEM regions.

The table is the **causal-canary, all-accept fixture**. It does not report target
acceptance or throughput. Byte totals are per verification step. Optimistic PI
counts each distinct expert once across loops; executable PI includes reloads.

| Context | M | Expert union across 10 layers | Optimistic PI B | Executable PI B | SD B | Fixture arena B |
|---:|---:|---:|---:|---:|---:|---:|
{table}

The host CRC oracle stores immutable producer versions; the arena replay reuses
finite address ranges. Patterns repeat every 32 bytes, and CRCs cover every
logical byte including tails. The operator semantics are bounded hash/canary
transforms and token recurrence, **not transformer arithmetic or full-model parity**.
The immutable oracle and arena share pure fixture operator definitions; this is
a transfer/lifetime differential check, not an independent arithmetic derivation.

Fixture arena peaks of {minpeak:,}–{maxpeak:,} B cannot establish candidate fit.
They exclude the unresolved linked executable/system baseline and use scenario
representations and lifetimes. The source's additive context-256 streamed-head,
single-staging scenario is **7,966,616 B**, already **369,136 B above** the strict
7,597,480 B budget before unresolved terms. Reject that **unchanged additive
memory scenario** as a strict fit; do not claim the whole architecture is proven
impossible or fitted by the smaller canary arena. A linked candidate allocation
trace must replace the additive anchor and every unknown term.

## Bounds, timing and highest-impact gaps

The separate optimistic service screen is symbolic:

`T_service >= max(S_PI, S_SP, S_RSP, S_CPU, S_SD)`;
each S is nonoverlapping service demand on its own resource. The optimistic
PI payload is `8,751,360 + 1,089,792 + 495,360*sum(layer union) + 272*M`.
This concrete one-bank schedule adds another `495,360*sum(layer union)` for
loop reloads. SP byte totals, CPU memory copies, attention work, overlays and
SD demand are recorded separately. No applicable per-class maximum service rate
or exact duration exists for the candidate, so **no valid numerical candidate
lower bound is available**.

The dependency wall model is separately
`finish[e] = duration[e] + max(finish[d] for d in deps[e])`, with resource-order
and ownership fences. Unknown durations remain null and the result is
**INDETERMINATE**. Its structural test uses arbitrary unit costs solely to check
the recurrence and interval unions. Compound-node resource spans are conservative
reservations, not measured engine-busy intervals. Do not sum overlapping resource
windows or add PI+RSP+SD busy times to infer wall time.

For orientation only, dividing the M=1 optimistic bytes by the historical
11.7 MB/s pipeline rate yields **1.264532 s**, and the executable bytes yield
**1.687917 s**. These are **conditional sensitivities**, not valid candidate
bounds, predictions, measured times or a time-based kill. The declared rate was
measured on another transfer/pipeline domain. The actual committed-text
denominator remains null; fixture outputs must never replace it.

Ranked decision gaps (full per-event ledger includes all {ledger['coverage']['event_kinds']} kinds):

1. Strict memory, real asset addresses and numerical ABI: close before claiming
   a candidate can execute. N6 fails closed on seven runtime-read families and
   its paging policy is NOT_QUALIFIED. N1's snapshot has 34/42 exact primitive
   checks and unresolved scale, rounding, tail, overflow/tie and Engram cases.
   The trained diagnostic Q15 comparison changes 6/1,200 routes; this is not a
   quality loss estimate or complete deployment acceptance.
2. PI transfer service and finite expert staging: address/size/issue/cache and
   contention classes, actual route unions and cross-loop reload retention.
3. Exact matrix/SP/RSPQ/overlay bodies: all shapes, metadata, tails, queue-full
   behavior, submission, flush, waits and final output drains.
4. Attention/KV/RoPE/norm/SwiGLU and complete streamed head/argmax: exact deployed
   representations, code placement, temporary lifetimes and CPU/SP traffic.
5. Real Engram request ordering/transport/deadlines and cache visibility: eight
   sectors per position do not supply eight calibrated service durations.
6. Actual drafter/acceptance, N4 state semantics, visible rendering and sustained
   output receipt: these determine actual committed progress and full wall time.

Final lane documents were also read and revision/hash pinned in
`lane_document_receipts.json`. The [N1 report](/SCO/issues/SCO-173#document-report)
explicitly concludes **strict parity FAIL, complete deployment ABI MISSING**;
the [N6 report](/SCO/issues/SCO-178#document-report) keeps the current candidate
unvalidated for lack of a tensor/section map. Their completed investigations do
not convert this fixture into an accepted numerical or address-bound trace.

Historical evidence is linked **only as domain context**. The A2 P3p paired router
delta +0.108 ms depends on fence waits and I-cache placement; it is not an event
price. SOL11's 6.674 ms Engram compute does not include real SD service and cannot
be added to candidate wall time. The 947.242 ms Tick two-loop result is a
SIM/extrapolated A2+SD8/rank-head stand-in with omissions; it is not this graph.
The Q6 event plan is NOT_REGISTERABLE and does not give transferable queue/SP
durations merely because payload sizes overlap. Pipeline instruction libraries
are SIM/uncalibrated and are not numerical or coherence oracles.

## Timer boundaries, kill decisions and exact next step

A future whole-step Count window starts **before snapshot, draft and first
request**, and ends **after repair, state commit, rendering and all engine drains**.
Retain a visible-output-fence-to-visible-output-fence steady window, plus separate
boot, prompt ingest/prefill, first-output and full prompt-to-visible durations.
Use raw modular Count deltas accumulated into uint64 for long runs; any seconds
conversion needs its own calibration provenance. No Count samples were acquired.

- Any live overwrite or unavailable route/data dependency rejects the affected
  proposed schedule. The adverse fixtures exercise these rejection paths; the
  final fixture graphs pass them.
- A measured-domain optimistic floor **above one second per actual committed
  text output** rejects the schedule. Here it is **NOT EVALUABLE**, because no
  valid candidate bound or actual text denominator exists. Below-threshold
  sensitivity alone would not establish speed either.
- The unchanged additive strict-memory scenario fails its budget screen.
  Numerical/quality/whole-candidate PHYS acceptance remains unestablished.

Exact HOST commands and final outcomes:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 novel_n2_shadow_decoder/pin_sources.py
PYTHONDONTWRITEBYTECODE=1 python3 novel_n2_shadow_decoder/shadow_decoder.py > novel_n2_shadow_decoder/replay.log 2>&1
PYTHONDONTWRITEBYTECODE=1 python3 novel_n2_shadow_decoder/make_ledger.py
PYTHONDONTWRITEBYTECODE=1 python3 novel_n2_shadow_decoder/write_report.py
git diff --check -- novel_n2_shadow_decoder
```

Replay terminal result: `cases_passed=48`, `adversarial_tests_passed=13`,
`timing=INDETERMINATE`, `physical_operations=0`. All JSON graphs and their microtrace
byte conservation are reproducible with Python's standard library only. A host
build or upload readback would not demonstrate physical execution; neither was
performed. No EMU/SIM timing execution, console/SC64 lock/upload/reset/power,
GPU/training/scoring, paid service, private corpus text or lockbox access occurred.

The next HOST increment is to bind the final N1 numerical/export ABI and N6
tensor-level map, then replace canary operators and materialized copies while
rerunning these same byte/ownership checks. The exact missing-build list is in
`implementation_packet.md`; no candidate ROM is claimed. Later physical work
belongs to the Lead with separate explicit operation authorization and current
exclusive device ownership. This report initiates none of it. Ordinary deliverable
review is handed to the commissioning Lead on this issue, without another
privacy or independent-review gate.

UNCLEAN residuals: no trained-candidate quality or numerical proof; fixture
packing/KV/media/operator choices unbound; complete ELF/heap/stack/VI/tokenizer
high-water absent; exact timing unpriced; legacy 178 train/4 validation hits
unmapped and semantic/source-family/SFT overlap coverage incomplete. No
clean-data claim is made; the lockbox role was never accessed, trained on or scored.
'''
(H/'report.md').write_text(text)
print(json.dumps({'report_bytes':len(text.encode()),'report_sha256':sha(H/'report.md')}))
