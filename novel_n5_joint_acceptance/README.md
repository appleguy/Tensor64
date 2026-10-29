# Joint acceptance and routed-traffic adapter

**HOST execution / SIM payload and memory accounting; UNCLEAN. No target-student acceptance measurement exists in this deliverable.** No GPU, MPS, training, teacher scoring, console, private prompt or lockbox input is used. Python's standard library is sufficient.

`joint_trace.py` imports a joint transaction trace, validates its causal graph, executes its scalar fixture operations under a requested schedule, verifies committed outputs and retained state against an independent scalar serial oracle, and emits per-event/per-step accounting. `fixtures.py` constructs six public synthetic cases. `trace.schema.json` describes the interchange format. `test_joint_trace.py` exercises the instrumentation, including negative controls. The CLI deliberately accepts only the `public_synthetic` role in this revision; it cannot accidentally treat a training/lockbox trace as an evaluation. A real student bridge must be explicitly implemented and validated when the pinned checkpoint and N4 numerical transaction policy exist.

Run from this directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_joint_trace
PYTHONDONTWRITEBYTECODE=1 python3 fixtures.py --out results_small
PYTHONDONTWRITEBYTECODE=1 python3 fixtures.py --out results_source_geometry --source-geometry
PYTHONDONTWRITEBYTECODE=1 python3 joint_trace.py results_small/traces/mixed_prefixes_m4.json --policy finite_w2_c1 --output replay.json
```

**Width convention.** M is the maximum number of proposals, K is the actual proposal count, and Q=K+1 input rows are executed. The first row consumes the pending anchor; the other rows consume the proposed tokens. Row j predicts proposal j, and row K supplies a full-accept bonus. This explicitly pays for the bonus row. Empty proposals still execute the anchor row. A fixed output budget or EOS can suppress emission, but cannot refund already executed input rows or reads. Do not compare these widths directly to a source that calls its verifier-row count M.

**Transaction boundary.** Each step starts with a committed prefix and its last output token pending as input. Accepted prefix plus correction/bonus/target-only tokens are the only committed outputs. Retain the first `committed_outputs` input-row state signatures; discard the rest. The final output remains pending for the next step. All Q transaction-state allowances remain allocated until the step ends. This is a synthetic deferred-input contract, not proof of target KV, recurrent state, convolution, RoPE, or 256-context rollback. N4's real-graph contract takes precedence when available; see the report for its observed availability.

**Serial comparator.** Execute one target row per actually committed token, with the same synthetic history and route IDs on the surviving branch. Both paths start with cold payload caches at their transaction boundaries. Serial uses a one-row transaction; speculative policies use one verification transaction. Cross-token/transaction cache retention is excluded for both. Draft and prompt-prefill work are unpriced, not free. The compared ratio is `sum(executed external payload bytes) / sum(committed outputs)`; no product of separately averaged acceptance and union numbers is used. The journal records bytes before rollback, including rejected suffix work.

| Policy | Activation row window | Expert staging | Shared/head staging | Scope |
|---|---:|---:|---:|---|
| no_regroup | all Q | scratch bank, load every use | retain each unique tensor | Causal reference with unlimited activation/shared storage; no expert reuse |
| ideal_regroup | all Q | unlimited keyed by layer and ID | retain each unique tensor | Causal unlimited-storage upper bound, not deployable |
| finite_w2_c1 | 2 | one LRU bank | one staging slot | Executable HOST scalar schedule |
| finite_w4_c2 | 4 | two LRU banks | one staging slot | Executable HOST scalar schedule |
| serial | 1 | scratch bank, load every use | one staging slot | Matched output comparator |

Tiles are contiguous and complete before admission of the next tile. Within a tile, execute available resident and route events before expert groups; group only **currently released** routes. A bank is identified by `(layer, expert_id)`; equal numerical IDs in different layers are different weights. Finite policies reload evicted banks and shared tensors. An actual expert reload is a load of an already-seen bank within the transaction. Unions are reported independently and never substituted for loads.

**Causality and deadlines.** `current` releases a route after that row/layer's resident event; `early_layer` after that row's first resident event; `prev_token` after the previous row's final expert event; `prev_token_early` after the previous row's first resident event. Row zero's previous-token input is committed initial state. Earlier-position resident events also precede later-position resident events at each layer. Every expert consumer requires its own route event. `ready_ordinal`, `load_or_hit_ordinal`, `deadline_ordinal` and `logical_lead_events` are host graph event indices. Loading is synchronous at the consumer in this model; elapsed transfer/compute time is not invented. Physical deadlines and their pass/fail values are null. `forced_order` rejects a schedule that consumes an unknown route. Identical routes and acceptance under different release dependencies can cause different finite reload traffic.

**Live bytes.** The ledger allocates output before freeing final-use inputs. It reserves row transaction state at input admission and retains it through commit; all Q row metadata is live. It includes expert buffers, shared/head staging, one sequential Engram request buffer, and an explicit synthetic resident base. Unlimited shared storage uses each tensor's actual declared size; finite shared slots reserve the larger shared/head size. Per-component peaks need not occur at the same event and must not be added as if they do. `total` is the actual peak of their simultaneous modeled sum. Python process memory is not measured. These are declared buffer assumptions, not a linked RDRAM layout, and omit full model residency, decoder KV/state, allocator/runtime/stack/video and real DMA consumers. `live_limit_bytes` can reject a policy exceeding an explicitly supplied modeled budget; no N64-fit conclusion is made from the defaults.

| Field | Measured/countable in this delivery | Assumed or missing |
|---|---|---|
| proposals/accepted/corrections/bonuses | Executed public fixture counts and exact tokens | Acceptance was deliberately constructed; no quality/population estimate |
| routes/union/reloads | Executed fixture route IDs and load/hit sequence | IDs selected by deterministic pattern, not a trained router |
| readiness | Validated causal event dependencies | No CPU/RSP/PI service clocks or physical deadline |
| input/Engram | Executed input rows and declared requests, including rejected suffix | One row lookup and fixed request count; no trained table/cache trace |
| payload bytes | Exact sum of counted events times declared payload sizes | Small geometry is invented; source geometry uses plan §6d constants |
| live bytes | Event-lifetime maximum under explicit allocation rules | Buffer sizes and synthetic base; no whole-model fit |

`results_source_geometry` uses 10 independent top-1 routed layers, 10 experts per layer, 495,360 B/expert, shared total 8,751,360 B, head 1,089,792 B, 272 B/input row and 8×512 B Engram requests/row. These are source-inspected byte assumptions from `multi_position_v1.py`, not measured transfers. The scalar graph is still not Arch A's two-loop-per-group graph: it does not implement raw router gates, expert capacity/drop, attention, QAT or Engram numerics. Source geometry's activation/state/resident-base sizes remain synthetic. No byte-only survivor is a speed or N64-memory promotion.

**Scope for a real replay.** Required: a hash-pinned trained Arch A checkpoint with the Global-mass 16K tokenizer `b6f63c50…`, full config/source pins, a public non-lockbox evaluation manifest, a proposal generator, and N4's validated incremental/deferred-input transaction ABI. Instrument real input rows, raw route IDs per physical bank/loop, Engram addresses, actual verifier state retention, and live allocation events. Replace the scalar backend; compare a bounded CPU replay to the identical student's serial generation. Do not feed Dory routes, the tiny sealed scorer, random parameters, or training windows into this bridge as target acceptance. Current artifacts retain all source-receipt residuals listed in each trace.

The table JSONs include denominator counts, per-position proposed/reached/accepted counts and `sparse_tail` for fewer than 30 reaches. That cutoff is a disclosure flag, not a confidence interval. These controlled fixtures have no statistical target-acceptance interpretation even when counts are large.
