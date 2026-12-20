# N1 Keras input for Tick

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

All costs and hardware assumptions come from the M19 console19 scenario. No policy establishes console performance, held-out accuracy, an optimization bound, actual expert identities or bus/cache contention. Keep cold, cyclic and structure results distinct.

Acceptance checks (requires the local stack, M19 checkout and its dependencies):

```sh
"$STACK/.venv-n1/bin/python" -m unittest codesign.event_sim.test_n1_keras
```
