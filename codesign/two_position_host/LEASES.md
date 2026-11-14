# b-wza2 host route-union lease model

This is a **host-only, postprocessed allocation model**, not an implemented
layer-major verifier, observed weight load, Tick prediction, console result, or
speedup. `verify --lease-trace` records the existing serial host backend's
actual ordered `(layer, expert)` selection callbacks for each evaluated
candidate in the existing acceptance/rejection checks. Target integer kernels,
EOS, sampler, snapshot and rollback logic are unchanged. The callback is not a
PI transfer or a weight lease.

`lease_model.py` fails closed unless each candidate has exactly two selections
per physical layer and the same expert on both visits. For each of five
2-layer groups, it constructs a hypothetical union of experts across all
*evaluated* candidates, reserves one shared payload per layer and one payload
per distinct `(layer, expert)`, emits readers in each candidate's observed
within-group order, and retains every lease until all those readers have
finished. In particular, a second candidate evaluated on a wrong first draft
is included even though it is later discarded. A rejected second proposal
still evaluates the second target position. A first EOS proposal rejected
against a non-EOS target has only one candidate trace.

The model assumes routes are already known, all union weights can be acquired,
one complete group is resident at a time, and the next group begins only
following release; there is no prefetch or double buffering. The resulting
acquire/read/release sequence is a **proposed lease trace**, not evidence that
its group traversal is causally achievable. The early-router dependencies,
causal attention, exact numerical ordering, route publication and scheduling
must be implemented and validated before treating one fetch per union as
achievable. The ledger does not price drafter, target computations, rejection,
commit, traffic outside weights, or physical transfer. It excludes the extra
serial-reference and next-step checks used by the host test. It does not
measure acceptance rates.

The payload sizes are the G3 geometry in
`codesign/binding_chain_750/lever9/price_schedule.py`: 883,328 B shared and
495,360 B per selected expert per physical layer. One group at a time is a
specific no-overlap model, not an upper bound for a pipelined implementation.
Every event carries the modeled current live group payload, plus a conservative
co-residence of all six host snapshots (6 × 870,896 B). These component totals
are **not a complete upper bound or a measured peak**: model and backend
allocations, weights elsewhere, activations, ring fragmentation/alignment,
allocator metadata, code, DMA/PI buffers, and other state are excluded. The
host snapshot representation is not an N64 allocation plan. The historical
three-slot payload comparison is arithmetic only, not proof of memory fit;
repacking would displace prefetch and needs a new ownership schedule.

The opt-in real-bank replay on 2026-11-13 returned 0 and retained the pinned
first/second output and existing rollback checks. Its serial traces include
three distinct-route layers out of ten for both acceptance and first/second
rejection. Those cases give modeled chain payload 15,272,960 B per pair and
peak one-group payload 3,252,736 B; including the six host snapshots gives
8,478,112 B for those **declared components only**. The rejected-first case
still charges the entire second trace. The false first-EOS draft evaluates one
candidate and gives 13,786,880 B modeled chain payload and 2,757,376 B peak
one-group payload. This is one preserved prompt, not a route-distribution study.
The prior natural generation emitted EOS at position 147 and did not reach the
context boundary. The separate teacher-forced boundary fixture is not a
natural trajectory.

Reproduce on CPU, using the previously documented local bank:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 codesign/two_position_host/run.py verify \\
  --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin \\
  --lease-trace --timeout 120 > routes.log 2>&1
PYTHONDONTWRITEBYTECODE=1 python3 codesign/two_position_host/lease_model.py routes.log > leases.json
PYTHONDONTWRITEBYTECODE=1 python3 codesign/two_position_host/test_lease_model.py
```

The preserved [host selection log](lease-routes-20261113.log) SHA-256 is
`c6673fb88c6005039ec8214c12ca3dc2ffb54a09a2e9fd1fc613ade812ef0523`.
The generated [modeled lease ledger](lease-model-20261113.json) SHA-256 is
`0a063dac2d4a7e57d5a42fbc0b09fa8d5f81b4e96e578f517a12263fc4dbdca4`.

## Tick interface and remaining work

`codesign/tick_e2e/event_ir.py` represents each region generation as a `Lease`
with acquire/release event IDs and validates every declared reader lies between
them, as well as ordering successive generations. Resource-bearing `Event`s
need service references; byte transfers use `Quantity`. The existing
`g3_recipe.py` is a single-token recipe with existing route and ring fences.
This ledger is not a Tick `Graph`: its coarse modeled readers do not include
router publication, Q/K/V causality, per-kernel reads, PI/SP ownership,
interrupts, resource service bindings or the commit/rollback path. No graph is
marked complete or priced here. A future two-position graph must derive those
edges from an executable exact schedule, represent discarded work and dynamic
EOS/context shortening, bind measured services, and validate both lifetimes
and peak live allocation before any throughput claim.
