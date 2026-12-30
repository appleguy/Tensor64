# V6 physical whole-run calibration

`b10.json` covers the 25-token prompt through its 11 decode decisions. `b18.json`
covers the legacy default 23-token prompt through its three decode decisions.
Both include the STOP decision and independent handback. The b18 +0x460 and
+0x340 holdouts are outside this build menu.

Prices are integer CP0 Count ticks. Kernel work is operator wall outside the
reader, excluding the residual `rest` operator. Exposed SD and PI are nested
reader clocks. Other includes the remaining reader time, residual work, setup
and handback. These four components sum to whole-guest Count. OP6 is a
diagnostic clock already inside its parent phase.

Regenerate a compact calibration from the named raw score and its matched
`whole-run-v1` source manifest, from the repository root.

```sh
PYTHONPATH=. python3 -B benchmarks/n64/tinybrain_staged_native/plan_measurements.py \
  "$RAW_SCORE" "$SOURCE_MANIFEST"
```

- b10 uses `B10-EXEC-DOWN-SIM-SCORE.json` and the warm-router whole-run manifest.
  Pass `--timed` and `--lane` for the source binding's relative references.
- b18 uses `B18-SECTION-LANDING-ISSUE-SIM-SCORE.json` and the five-arm scored
  conflict, clear, early0, serial700 and serial0 manifest.

`contents-v1` checks the original recipes and input contents. The ordinary
builder can instead use `actions-v1` after regenerating each recipe and
collecting its final SDK measurement. Each row supplies `variant`, `arm`,
`bundle`, `final_map`, `sdk_outcome`, `guest_mode`, `text_placement` and, if
applicable, `dense_index`. Paths are relative to the generated manifest. The SDK
outcome carries the actual ROM hash and complete final symbol map identity.
The selector also compares the local final map, normalized generated plans,
bound workload, grants, and runtime options. The full measured candidate set
must match for ranking. Otherwise the incumbent keeps its own build identity
and gets no timing. The final SDK link verifies the selected ROM and map again.

Use `dense_action` to locate a matching candidate in a generated catalog.
`dense_index` records the historical menu ordinal. The rebind compares the
selected windows, issue order, program and emitted waves by contents.
`read_only_arena` records linked historical geometry. It confers no address
grant on a new build.

Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
