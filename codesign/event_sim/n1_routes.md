# N1 ordered-route accounting

## Keras reference replay

Use `--source-format seeded-v1` with the full-size CPU reference produced by `bench/reference_routes.py` in the N1 stack checkout. Supply the checked Keras JSON and the generated route file with its SHA-256. Tick verifies the independent release report, graph bytes, variant, both document resets, five masked positions and the order of all 59,040 expert IDs. KEEP8 must also preserve each first-pass anchor. The replay works with the Python standard library and the graph reader.

This check uses seeded weights. It establishes that Tick consumed the routing decisions from the same reference computation. Actual checkpoint distributions, console placement and device timing require separate evidence. Earlier captures retain their recorded provenance.

## Historical captures

This standalone host tool validates the Keras call order and counts hypothetical expert-object reads with two policies: no retention (every expert access reads once) and an LRU carried across visits and live tokens. A cache key is `(shared core letter, expert ID)`. `--capacity-bytes` and `--expert-bytes` are explicit assumptions, not measured layout. Cache starts empty and is cleared at each reset. Masked records contain no routes; live positions must begin at zero after reset and increase by one. This is not Tick timing, a packed-weight layout, transfer overlap, or a speedup estimate.

An available project artifact is `codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/readiness-20261219/interface/prefix.json` relative to the workspace. Its README and `verify_prefix.py` identify an early step-4096 host control checkpoint and all-live single-document prefixes, with only each prefix's final-token ordered routes. Prefix lengths 1–4 form a contiguous sequence; length 8 leaves three unknown tokens and is excluded. The artifact does **not** identify the Keras graph, and the tool reports that binding as unverified. Weights and mature console layout are absent. No KEEP8 capture is claimed.

From `repo`, using the workspace paths explicitly (replace the example capacity and bytes with declared assumptions):

```sh
STACK=../codesign/l1-20261211/lead/stack-20261219
PREFIX=../codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/readiness-20261219/interface/prefix.json
"$STACK/.venv-n1/bin/python" -m codesign.event_sim.n1_routes \
  "$STACK/evidence/v1/ctrl.keras.json" "$PREFIX" --source-format prefix --mode int \
  --routes-sha256 7a94335f199e2474fdb0e3e07b7a0527e665386992667b898a0289335fe33c14 \
  --capacity-bytes 8192 --expert-bytes 64
```

For a new capture, `--source-format ordered-v1` expects a JSON object with `format: "n1-ordered-routes-v1"`, `graph_sha256`, `arm`, `checkpoint_sha256`, nonempty `provenance`, and `tokens`: each token has `position` (integer), `reset` and `live` (booleans), and `routes`. A live token's routes are 15 lists of 32 distinct ordered integer IDs in 0–255, in A–E pass order; a masked token has `routes: []`. KEEP8 requires each core's later first eight IDs to match its first visit. Graph and route file hashes are checked, but a capture's declared graph binding and provenance are not independent attestation. Obtain a complete, matched capture and packed object layout before treating this as a workload result.

Run `python -m unittest codesign.event_sim.test_n1_routes` from `repo`; real-prefix test skips when the project capture is unavailable. No network or accelerator is used.

## Flux NPZ captures

`--source-format flux-npz` reads the separately supplied NPZ and metadata only after checking each caller-supplied SHA-256. It requires `ids[15, tokens, 32]` as int16, verifies the capture's internal `export_hash` against the C-order ID bytes and the metadata receipt, and checks document transitions against reset markers. The archive has no live-mask array: all exported positions are assumed live. It emits no token IDs, document IDs, or raw routes. The recorded graph is not cryptographically bound to the new Keras artifact; geometry checks do not prove identity. The two metadata files identify the same early 163,840-step checkpoint, but no packed weight bytes accompany them.

Example from `repo`:

```sh
STACK=../codesign/l1-20261211/lead/stack-20261219
INPUT="$STACK/proof/run/route-inputs"
"$STACK/.venv-n1/bin/python" -m codesign.event_sim.n1_routes \
  "$STACK/evidence/v1/ctrl.keras.json" "$INPUT/capture-doc128-4096tok.npz" \
  --source-format flux-npz \
  --routes-sha256 b607e76c6e0edfa6ac5c92d204c0cafb3150b91924e7456857704c8f0ab7c688 \
  --metadata "$INPUT/capture-doc128-4096tok.npz.meta.json" \
  --metadata-sha256 6956c8b6a0698d26268019fdc533bc65c944f49e161d7db3013feec57195ddab \
  --expert-bytes 41280 --capacity-bytes 6604800
```

The M19 planner defines a 41,280-byte raw expert block as 40 × 1,032-byte tiles. It separately models an 8-byte PI lead-in and address allocation, which this object-count experiment excludes. Capacity is only the expert cache, not the entire RAM budget; even a capacity below 8 MiB is not thereby feasible, and larger capacities are reference scenarios only. LRU persists between tokens and visits but flushes at each document reset. Reported overlap counters measure sets of IDs at the same site on consecutive live tokens and between each core's first and later passes; they are not ordered-list equality or cost estimates. A cold read means one read for each selected ID at each visit, including repeated IDs at later visits. No IO time or latency savings are inferred.
