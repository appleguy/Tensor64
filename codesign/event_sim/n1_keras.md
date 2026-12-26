# Model graphs for Tick

Use `python -m codesign.event_sim.model_graph GRAPH` to inspect a graph. The
default policy is `topology`. The original `n1_keras` command keeps its cold
schedule default. Both commands accept the same policies.

| Input | Policy | Result |
| --- | --- | --- |
| Keras 3 Functional JSON or flat ONNX | topology | NetworkX node-link JSON, no cost |
| Tied dense Keras projection graph | dense-screen | Existing ArmSpec cost screen only |
| Static single-position Keras or ONNX graph | projection-tick | Packed projection traffic, resource schedule, explicit operator cuts |
| N1 ctrl, KEEP8, passbias | structure | Validated N1 workload |
| N1 ctrl, KEEP8 | cold | Single-token schedule and memory placement |
| N1 ctrl | m19 | Replay of the archived resident schedule |

### Inspect before assigning costs

The optional reader uses NetworkX 3.7 and ONNX 1.24 for ONNX files. The
Keras input is plain JSON. Neither path executes model code. Pass the result
to `networkx.node_link_graph(data, edges="edges")`. A separate node represents
each call, with parallel edges for repeated inputs. Layer names link calls to
one configuration. Ports, slots and scalar keyword arguments preserve which
history and visit a layer uses. Nested Keras layers remain opaque. ONNX reads
the outer graph without loading external weights. Embedded initializers are
parsed in memory. Nested control flow and sparse initializers are unsupported.
Keep the original model for operator attributes and arithmetic.

### Lower supported projections

`python -m codesign.event_sim.model_graph GRAPH --policy projection-tick`
lowers bias-free linear Keras Dense, ONNX MatMul with a rank-two initializer,
and one-row ONNX Gemm with an optional transposed weight. Activation leading
dimensions must be statically one. W4 uses 32-output × 64-input tiles with
eight bytes of scales per tile. Add `--w8-weight NAME` for a 512-input weight
with full 128-output bands. NAME is the ONNX initializer or Keras layer name.
The schedule uses two PI staging buffers and tracks their last readers.

The result separates bytes read per call from bytes stored per shared weight.
Every unsupported call appears in `operator_cuts` and preserves dependencies
as a fence of unknown cost. Shape adapters can supply per-call service estimates
for specific cuts to schedule them on the same resources. The generic CLI prices
cart-sourced projections and cannot predict full decode latency, SD placement or
memory fit by itself.

`python -m codesign.event_sim.h1_k1_tick --context 128 384` builds weight-free
H1 and K1 topology descriptors from trainer revision `07e7958ee`. It reports
K1's tied projection traffic and separate KV histories, plus H1's per-visit
recurrent and convolution states. Its second schedule assigns the GQA proxy
to the RSP at the actual attention calls. GDN2 compute, recurrent state
traffic contention and end-to-end timings still need calibration.

`python -m codesign.event_sim.haidass_tick --context 128 384` authors the
Haidass 146M Instruct shape graph from its pinned source architecture and
uses the same projection path. Its stateful cuts have cache bounds and a
separate attention service estimate. It requires no checkpoint weights.

Use the [M1 export](../../trainer_longrun_qk/pkg-launch/workflow/production.md)
for M1. Its two depths have 38 calls and 87 edges or 54 calls and 128 edges,
including input nodes. The post-lookup anchor feeds 10 or 15 sites. The N1
recipe graph alone cannot describe these operations. Do not assign N1 costs
to an M1 export.

### Screen a dense checkpoint

From the repository root, use Keras 3.16 with the torch backend to author a
weight-free graph. The second interpreter uses the Tick requirements.

```sh
KERAS_BACKEND=torch "$KERAS_PYTHON" -m codesign.event_sim.dense_keras \
  codesign/candidates/real-checkpoints-v2/results.json \
  --candidate HuggingFaceTB/SmolLM2-135M |
  python3 -m codesign.event_sim.model_graph /dev/stdin --policy dense-screen --context 128
```

A local Hugging Face Llama config.json can replace the catalog and candidate.
The projection graph uses stock Keras layers on the meta device. It captures
uniform causal grouped-query projections, RMS norms, SwiGLU and a shared
embedding/readout. It omits rotary math and incremental cache updates. It
does not load a checkpoint or establish numerical equivalence. The reader
checks the edges before passing dimensions to the existing Tick cost model.
Unsupported structures must never silently inherit a timing profile.

The SmolLM2-135M base and Instruct geometries both give 67,765,248 bytes
for matrix weights with one scale byte per 256 four-bit values. This exceeds
64 MiB before program space. The historical screen assumes a resident head
and 19.46 MB/s PI. That head alone exceeds RAM. Whole-token time stays
unknown. A deployable plan needs tiled vocabulary streaming, page boundaries,
KV ownership, measured CPU and RSP work, and cyclic placement with prefetch.

Run `test_model_graph` with the graph stack. Run `test_dense_keras` with
Tick and set `KERAS_PYTHON` to the graph interpreter. The round trip checks
both SmolLM2 checkpoints, both Wisp sizes and Monad against the catalog.

### N1 scheduling

This adapter reads the three checked N1 Functional JSON variants without Keras or PyTorch. The N1 reader validates topology, shared visits and KEEP8 anchors; the existing M19 rules lower those calls to operations and memory blocks. Tick schedules or replays that workload, and M19's independent checker validates the addressed plan. It does not execute model arithmetic.

### Attention history in the M19 profile

All policies check the projection chains before scheduling. Repeated visits share a layer's weight blocks. The simulator records a distinct logical history for each of the 15 visits, the two stems and the coda. Each E visit rereads its own keys and values once. This adds query and output work without creating another history. The v1 planner reserves 1,216,512 bytes across the 18 histories at context 128. The adapter checks that aggregate against the fixed profile. A different profile needs its own budget.

The `attention` receipt records these logical owners and the aggregate allocation. It cannot prove the physical ring-buffer addresses, model arithmetic or actual console timing. The checks leave the planner problem and all task durations unchanged.

### Run from the Tensor64 repository with the N1 environment installed

```sh
STACK=../codesign/l1-20261211/lead/stack-20261219
"$STACK/.venv-n1/bin/python" -m codesign.event_sim.n1_keras \
  "$STACK/evidence/v1/ctrl.keras.json" --policy m19 --out /tmp/n1-tick.json
```

`--policy structure` validates and reports all three variants without a timing, plan or trace. `--policy cold` schedules a single token from empty residency with bounded `--lookahead` PI prefetch and first-fit memory. `--policy m19` replays the checked control resident steady-state plan, including next-token prefetch; it is not a new search or a cold run. Pass bias has no price model and cannot be timed; KEEP8 uses static slots and control selection/mixing costs, not a measured route. Use `--plan-out` and `--trace` only for timed policies. Each output must be a new file in an existing writable directory, outside the stack and planner; existing files are never replaced. Multiple output files are not a transaction, so a later I/O failure can leave earlier files.

Cold starts with no data from a previous token. In the KEEP8 candidate, each of the five cores retains eight first-pass slots for visits two and three. That means 40 transfers for 120 uses of these slots and 1,651,200 raw bytes retained within a token. The control has no such held slots. The receipt checks these counts separately from the address plan.

N1 costs and hardware assumptions come from the M19 console19 scenario. Its archived sampling profile excludes the 500 µs table CRC added later to the live planner. No policy establishes console performance, held-out accuracy, an optimization bound, actual expert identities or bus/cache contention. Keep cold, cyclic and structure results distinct.

Acceptance checks (requires the local stack, M19 checkout and its dependencies):

```sh
"$STACK/.venv-n1/bin/python" -m unittest codesign.event_sim.test_n1_keras
```
