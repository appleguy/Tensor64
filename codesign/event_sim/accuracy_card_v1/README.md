# Tick SIM-vs-PHYS accuracy card

`card.json` reports narrow, evidence-scoped SIM-minus-PHYS errors for the existing Tick event simulator. It is not a whole-simulator calibration claim. SCO-296 remains an instruction-level FAIL; each row below is limited to the workload, metric, and hardware evidence named in its `scope` and anchors.

## Minimum resolvable deltas

Use a family threshold only when the proposed sweep result uses the same workload, metric, and unit as that row. Treat a predicted delta at or below the threshold as a tie. `null` means that the family is uncalibrated and must not be ranked.

| Family | Anchors | Evidence class | Minimum resolvable delta |
|---|---:|---|---:|
| RSP GEMV i4 | 0 | uncalibrated | — |
| SP DMA | 6 | heldout composition, scoped | 21.959 RSP clocks / 2,048-MAC tile |
| PI stream | 9 | held-out paired deltas, scoped | 0.441514667 ms/token |
| CPU tail/sample | 2 | held-out correction, scoped | 2.780646 ms/token |
| Engram read | 0 | uncalibrated | — |
| e2e token | 12 | held-out paired deltas, scoped | 0.325429333 ms/token |

The rule is encoded in `card.json`: paired variant-delta rows use the largest observed absolute delta error. SP DMA and CPU tail/sample compare absolute per-variant predictions, so their conservative difference threshold is twice the largest observed absolute error. All errors use the sign convention `SIM - PHYS`. The card rounds derived numbers to nine decimal places.

## Scope and limitations

- **RSP GEMV i4:** uncalibrated. The four-mode SCO-296 capture is a scalar control-op launch-to-HALT measurement, not a production i4 GEMV. Tick's current GEMV body does not include launch/poll overhead. Its physical capture is retained as related evidence, not misused as a GEMV anchor.
- **SP DMA:** two physical sessions on the `hide` ROM contribute the five component-fit arms; `all`, `pfout`, and `prod` are held-out arm compositions within those same sessions. The 6 anchors are the three held-out comparisons in each session. This is not an independent-session validation. Existing source labels the physical capture data `UNREVIEWED`; additivity and output direction symmetry remain assumptions under test.
- **PI stream:** three strict-passed fast/control round pairs for each of hold, schedule, and steady PI workloads. The approximately 19.459 MB/s fast-PI soak is context only, not a separate error anchor.
- **CPU tail/sample:** only the reported exclusive `epilogue + head` residual-correction predictions at widths 960 and 1152. It does not calibrate base Tick CPU work, the CPU-busy metric, the registered ten-stage sum, or a general CPU curve. The source report documents window and counter mismatches.
- **Engram read:** uncalibrated. The physical microbench reports 50 trials (`PI_FETCH_COALESCED_528B` p50 103 µs; `ENGRAM_E2E_STEP` p50 492 µs), but there is no same-scope prediction from the current Tick event simulator. Other Engram model reports use a different simulator.
- **e2e token:** 12 held-out paired variant-delta anchors: A schedule-vs-hold, B schedule-vs-hold, and C P2G/P3p vs P1G. These do not establish an absolute e2e token-latency error band. The historical L110 433.4 ms/token measurement in `docs/research_notes/ULTRA_DECISION_LEDGER.md` uses an older simulator path without a matching current Tick prediction, so it is excluded.

Every scored anchor in `card.json` cites the physical capture path, its SHA-256 where recorded, or both. The source manifest records hashes for the score/report inputs and the private PI capture index. Related evidence for uncalibrated rows is separate from the anchor list.

## Reproduce

From the canonical Tensor64 repository root, run:

```sh
python3 codesign/event_sim/accuracy_card_v1/build_accuracy_card.py
```

The builder uses Python's standard library, reads only existing score files/reports and the private PI capture index, and writes `card.json` with stable key ordering and a final newline. It does not import or run Tick, rebuild score files, or start hardware work. Re-running it with unchanged sources reproduces the card byte for byte.
