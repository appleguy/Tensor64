# Pass 22 delta: reject gate retiming; preserve late-tail evidence gap

This is an independent addendum while the shared SYNTHESIS.md/SOURCES.tsv remain owned by the sent M1 Web run. It records the local falsification and does not claim corpus saturation.

## Evidence checked

- Physical `ABBA_SUMMARY.json` (private source, read in place): A1/A2 last-32 are 796.826843/796.822952 ms/token; B1/B2 are 797.765063/797.765335 ms/token. Candidate mean is 772.178396 vs control 783.779425 ms/token, but `tail_nonregression=false` and `acceptance_pass=false`. B high-water is 8,265,128 B; descriptors are 30/token vs 20; physical PI-exclusive utilization is null. No private bytes are copied here.
- Existing `TAIL_GATE_REPLAY.json` and `policy_probe.py`: a research-only move of 56 tail-release dependencies from prefix issue to tail issue validates leases but leaves the six-token conditional cadence at 775.731499 ms/token and modeled FIFO gaps at 64.141952 ms/token for the last three tokens. Label is `SIM-UNVALIDATED-CONDITIONAL`; this is not a physical tail test.
- Existing B1 `telemetry.txt` identifies an 8-byte trace event contract, 16,384-byte main cap and 2,048-byte ISR cap, and aggregate release counts (`loads=2550`, `transfers=7650`, `max_in_flight=1`). The retrieved telemetry lines do not expose per-load issue, completion, final-reader release, IRQ/poll, or late-context wait timestamps. A trace contract/cap is not proof that those event classes were emitted or retained.

## Decision and discriminator

Reject implementing the tail-gate move: it changes no modeled cadence and has no observed physical event path supporting the hypothesized tail-blocked prefix issue. Do not increase ring depth: existing four-whole-shared alternative is slower and over the hard cap (see `ALTERNATIVE_LIMIT_REPLAY.json`). Current selected-layout headroom is only 92,100 B to hard limit and it already exceeds strict tier; neither average-only savings nor a PI-window proxy supports taking more memory.

No schedule/layout change is presently justified. The cheapest discriminating next step is read-only recovery/inspection of the original guarded trace artifacts to determine whether token-indexed, per-load `issue`, `complete`, Q last-reader, T W_D release, descriptor/ISR/poll and SP/cache service events were retained. If absent, define that minimum event set for a separately authorized capture/ingestion task; do not infer or fill missing events from aggregate token timings. Only replay a schedule candidate after those context-indexed dependencies are available, maintaining one PI DMA in flight, exact mapping/alignment/page constraints and final-reader ownership. Reject a candidate if mean and last-32 do not both improve robustly, any ownership/numerical check fails, or actual peak exceeds 8,357,228 B.

## Research state

This delta adds no independent primary-source discovery and does not meet per-topic depth/saturation or the three final saturated search-round criteria. M1 run `t64-t64-ring-research-draft-20261112` is SENT but has no collected reply artifact; M2 and integration are not triggered. Keep shared synthesis/source ledger unchanged until the M1 response is collected and gaps are reconciled. No hardware/GPU operation.
