# Image C variable traffic

Use [SPACE.md](SPACE.md) to build once with `--capacity stock --replay` and again in a separate native directory with `--capacity decode-short --replay`. Neither option changes the active gateware. The simulation requires the existing original RTL, chip models and a registered native build host. `+RP` reads a local numeric plan. `+COST` optionally applies a service schedule to the original simulated card. The code never invokes a hardware tool.

Run the Python modules from the repository root. `JOINT` is the measured joint comparison JSON and `MIXED` the independent mixed workload comparison JSON. `BUILD` must be accessible to the project native runner under the same absolute path. `OUT` is a new evidence directory. The second pair of commands uses a fresh output subdirectory. The inputs to the paced cases are derived only from the isolated PI, isolated SD or serial cases. Concurrent observations test the result.

```sh
python3 -B -m codesign.event_sim.sc64_joint.traffic "$JOINT" "$BUILD"
python3 -B -m codesign.event_sim.sc64_joint.replay_run "$JOINT" "$BUILD"
python3 -B -m codesign.event_sim.sc64_joint.replay_score "$JOINT" "$BUILD" "$OUT/base"
python3 -B -m codesign.event_sim.sc64_joint.paced "$JOINT" "$MIXED" "$BUILD" "$OUT/paced" --run
python3 -B -m codesign.event_sim.sc64_joint.paced "$JOINT" "$MIXED" "$BUILD" "$OUT/paced"
python3 -B -m unittest codesign.event_sim.sc64_joint.test_traffic
```

The runner makes up to two concurrent native calls. An unchanged plan may reuse a completed log in its own build. A new image or observer needs a different build directory. Do not use the presence of a log as a success signal. Both numeric closure and the final success marker are checked.

## Plan format

1. The header contains the descriptor count, PI request count, extra poll pause, phase before TAIL, whether all SD is serialized first, and whether the single seam negative control is enabled.
2. Descriptor records hold the SDRAM byte address, sector count and first synthetic card sector. The test uses at most 60 jobs at once, with 63 usable slots.
3. Read records hold the cartridge byte offset, length, required exclusive HEAD, source byte offset on the model card and launch delay. A negative value gives the earliest absolute tick. Slots and band numbers come from the planner. A zero guard is only legal for resident data disjoint from all destinations. A guarded piece must be fully covered by the announced jobs with the same byte ownership.
4. Optional costs give a final-poll time floor followed by one card access delay in card clocks per multiblock command. These are effective model parameters. The card model counts successful stops to index the next cost.

## Timing

`events.json` contains one row per request (`pi`), per descriptor (`sd`) and one final aggregate (`end`). All times are 100 MHz ticks since return of the PI TAIL task. `pi.before` precedes any required status polling and release delay. `start`, `first` and `end` are the address phase, first pin sample and bus return. `sd.rx` is payload arrival, `ack` is the last SD DMA transfer into the collector, `commit` is the last modeled SDRAM WRITE, `head` is the internal ring event, and `poll` and `visible` are the status-read bracket that exposed it. Several jobs may first be observed in the same poll.

The `unsplit125` case should fail at its first wrapped word. Only that planned error counts as a successful negative control. The main study reports no delivered throughput on it. Passing model data does not assert physical timing or actual host ACK behavior. `summary.json` contains the reduced data and metrics for the project's console tracking entry point.

See [continuation and receive timing](CONTINUATION.md) for the four-rank ledger, controlled adjacent CMD18 reads, late DAT injection, error retirement, and safe suffix retries in the pin model.

Author · Tensor64 FPGA · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.25
