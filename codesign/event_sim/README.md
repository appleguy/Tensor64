# x5v6 event token simulator (increment 1)

**Important:** This increment implements the discrete-event resource model and validates trace-anchored self-replay. It does **not** predict policy deltas, so do not use its matching wall times as a calibrated estimate or a claim that the -7.976 ms/token discrepancy is solved.

## Engine

- SimPy **4.1.2** required at import time. Integer CP0 ticks at 46,875,000 Hz.
- Deterministic tie order: transfer completion (0), ISR (1), CPU (2), issue (3); insertion ordinal resolves ties within a priority.
- CPU main process is preempted with `simpy.Process.interrupt`, RSP is a capacity-one FIFO, PI and SD share a capacity-one cart bus, and a second weight PI submission while one is outstanding is rejected.
- Three ring slots are keyed by full load ID modulo 3 and follow LOADING→LOADED→READY, with an explicit consume/reuse check.
- `trace.py` parses the original merged CSV and pairs CPU stage, cache, fence, RSP wait, PI, ISR, SD job/read, pass, Engram and token intervals. The first READY slots can be from untimed warm-up.
- `policy.py` encodes exact service conditions from the existing C hooks (no inferred scheduling latency).

## Repro

```sh
python3 -m venv /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/eventsim-venv
/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/eventsim-venv/bin/pip install -r codesign/event_sim/requirements-perfetto.txt
/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/eventsim-venv/bin/python -m pytest codesign/event_sim -q
/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/eventsim-venv/bin/python -m codesign.event_sim.cli --perfetto-dir /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/eventsim-perfetto <hold-trace.csv>
```

Use the base `requirements.txt` without Perfetto, which has existing Chakra import dependencies, when only the engine is needed. CLI replay always uses this physical capture's *own* durations and issue times and must not be scored as held-out accuracy.

## Next increment

Calibration input must be restricted to `p5_steady` and `p5_sd8_hold_steady`. Implement a standalone policy scheduler which derives *new* issue times from calibrated operation intervals, rather than replaying those of the hold capture. Save and commit the frozen prediction and SHA256SUMS **before** opening any `p5_sd8_sched_steady` capture. Use t64-codesign's strict Chakra/Perfetto exporter for ID-stable prediction-to-measurement correlations when the model-to-plan node binding exists. Do not silently map raw trace events to Chakra plan IDs.
