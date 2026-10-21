
# Held-out X5 v6 build receipt (2026-10-21)

Task: `2026-10-21_task_x5v6_group_loop_roms_v1.md` (from `t64-codesign`). Build and host tests only: no console, cart, USB,
serial or SD access; no `scripts/run_*` / `scripts/sc64_*` executed. v1-v5 and W7 files untouched.
Evidence class: HOST (build, host oracle, host tests). RDRAM and session-time numbers below are ANALYTIC, not measured.

## Commits
- `0f59fe0` x5v6 sources + builder + runner + verifier + tests (pushed to main before building; the builder refuses a dirty tree).
- This receipt is committed right after (`git log -- docs/research_notes/2026-10-21_heldout_x5_v6_build_receipt_v1.md`).

## What changed vs v5
Copy of v5 under v6 names (`benchmarks/n64/heldout_x5_v6/x5v6_*`, `scripts/build_heldout_x5_v6.py`, `scripts/run_heldout_x5_v6_physical.py`,
`experiments/t64_quality/{verify,test}_heldout_x5_v6.py`). Everything else is identical to v5 (FFN width path, Engram stand-in, SD job +
`sd8_hold`, P5 chain, 3 ring slots, trace record format, guards, `t64_crash_recovery_install()` first line, staged
sc64aux/telemetry/crash copies with equality-to-live check, icache alias check, hotset audit).

Parameters: `-DX5V6_G=<G>` (default 3), `-DX5V6_R=<R>` (default 2); Makefile vars `X5V6_G`, `X5V6_R`. Cases: `p5_steady`, `p5_sd8_hold_steady`
only (1 rep, traced).

### G/R-dependent sites changed
C (`benchmarks/n64/heldout_x5_v6/`):
- `x5v6_ring_sched.h`: `RING_LOADS_PER_STEP = 2*X5V6_G` (was 6u), `RING_LOOPS_PER_GROUP = X5V6_R` (was 2u); these macros are the single source for chain, main and tests.
- `x5v6_main.c`: `X5_GROUPS = X5V6_G`, `LOOPS_PER_GROUP = X5V6_R` (derive `LOADS_PER_STEP`, `PASSES_PER_STEP`);
  `core_names[3]` literal list -> `x5v6_core_<g>.bin` for g < G; six `EV_SLOT` args mask k to 10 bits (`& 0x3ffu`: identical for k < 1024,
  needed for G = 5 where k reaches 1279 and would corrupt the slot field); `X5_CONTRACT` line prints layers/groups/loops from the macros (was literal 6/3/2);
  `CASES[]` reduced to the two steady cases; comments (`tok_pass` range, boundary-log size).
  Already generic and unchanged: `read_resident_x5` (n_layers, n_groups, loops_per_group[g] from G/R), `map_stream_layer` (step_base), `stream_prepare_layer`,
  `stream_group`, `bnd[PASSES_PER_STEP]`, `total_loads = LOADS_PER_STEP * prompt_len`, model-shape check, transfer accounting.
- `x5v6_trace.h`: comments only (pass index 0..2GR-1; SLOT k is 10-bit). Record format unchanged.
- `host_oracle.c`: layer check `n_layers != 3 && != 2*X5V6_G`. `Makefile`: `-DX5V6_G/-DX5V6_R`, `DFS_FILES` core list from G, ROM title `T64 X5v6 F1344 G<G>R<R>`.
- Patched `e2e_core.h/.c` (builder `patch_gr`, applied after the v5 patches; every replacement asserted exactly once): `E_LAYERS = 2*X5V6_G` (was 6),
  `E_STEPS = max(2*G*R, 3*E_LOOPS_CFG)` (was 3*E_LOOPS_CFG = 12), `loops_per_group[X5V6_G]` (was [3]), `MAX_N_ENTRIES`, blob layer-count detection
  (`6 * E_NMAT * 2 + 8` -> `2*G*...`), `n_groups` (3 -> G) and `loops_per_group[g] = R` (was `[0]=2,[1]=2,[2]=2`). For G=3, R=2 every value equals v5's (E_STEPS = 12), so the struct layout is v5's.

Python:
- `build_heldout_x5_v6.py`: `BUILDS` table; `generate_inputs` (G, R); `extend_sections`; `make_group_blob` (R loops per group, byte-identical to v3's for R=2); `layer_geometry`, plan `transfers = 2G*128`,
  slot-rule text, `extra_state_bytes`, `session_seconds`, per-build output dir/ROM name/build id; manifest gains `build, groups, layers_per_group, loops_per_group, loads_per_step, passes_per_step, rdram_strict_bytes`.
- `verify_heldout_x5_v6.py`: `pass_load(p, step, G, R)` (was `p//4`, `step*6`, `loop == 1`), `range(12)` / `idx // 12` -> `2GR`, `analyze_trace` and `to_chrome` take `groups, loops` (manifest-driven in `validate_capture`); reports `rdram_over_strict_bytes`.
- `run_heldout_x5_v6_physical.py`: receipt/session label carry build, G, R; manifest must contain them.

### Weights, state and oracle
Generator and seeds per layer index are v5's: layers 0-5 (matrices, norms) and step rows 0-11 are byte-identical to v5 for every build (test-asserted). Layers 6..2G-1, their norms and step rows 12..2GR-1 come from
`default_rng(seed + 2)` (draw order: layer matrices in `MAT_SHAPE` order, attn_norm rows, ffn_norm rows, extra step rows). Step rows are group-major, `idx = group*2R + loop*2 + layer`. KV state, `attn_norm`, `ffn_norm`, `step_embed` and the
host oracle cover 2G layers and 2GR passes. g3l2's blobs equal v5's byte for byte (test).

Host oracle (positions 124-127, F1344), token id + logits CRC32:

| build | pos124 | pos125 | pos126 | pos127 |
|---|---|---|---|---|
| g3l2 | 3734 b89f0be9 | 3734 ec320e91 | 3734 4110c6bb | 3734 474aa5a4 |
| g4l2 | 3493 4e67f560 | 3493 78c1af8b | 3493 e2a5e8ee | 3493 e1853866 |
| g3l3 | 3734 e0324d4b | 3734 feb7517a | 3734 d91b0c7c | 3734 0caf189c |
| g5l2 | 4682 8c238963 | 4682 121792b6 | 4682 f65ceb80 | 4682 e37b7bab |

g3l2 equals v5 F1344 (`heldout_x5_v5/build_r3/f1344/expected.json`) at all four positions; the builder aborts otherwise, and a test checks the constant against v5's file.

## Builds
`/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/build_r1/<build>/` (`x5v6_<build>.z64`, `.elf`, `manifest.json`, `expected.json`, `engram_proj.bin`, `source/`, `build/`, `icache_alias_check.txt`, `icache_hotset_audit.txt`).
Command: `python3 scripts/build_heldout_x5_v6.py` from the committed tree (33 s for all four).

| build | G x R | loads/step | passes/step | ROM bytes | ROM sha256 (zhash) | build id |
|---|---|---|---|---|---|---|
| g3l2 | 3x2 | 6 | 12 | 10,895,360 | `5832f1fb68b47ac65fa68f71c254bf18c61399a68214717794ca7d30b288a590` | `t64rom1:x5v6g3l2f134496fc35fe20e90ea023` |
| g4l2 | 4x2 | 8 | 16 | 13,647,872 | `399317632506f20a6abfee980eadc015406e666a5291a6f9a02b66ca8a6859c1` | `t64rom1:x5v6g4l2f13446924ae53b1e6b1cc41` |
| g3l3 | 3x3 | 6 | 18 | 10,895,360 | `3430ae99af683c0a80bd493c74d11b72bb784a3a44a00698dea9ab8f291bfc04` | `t64rom1:x5v6g3l3f1344180503cedb7c58db32` |
| g5l2 | 5x2 | 10 | 20 | 16,400,384 | `a0e17943253cd57e5dff47c51ec20d73106de51ba38a662eee7588bac2f88aa7` | `t64rom1:x5v6g5l2f1344ed990e02b9b36e3de0` |

Alias check (`check_icache_alias.py --pair attention:lrintf`) and hotset audit (`audit_icache_hotset.py`): both exit 0 for all four (outputs in each build dir).
Layer record 1,378,688 B (slot 1,378,688; ring 4,136,064) for g3l2/g4l2/g5l2; g3l3 slot 1,380,736 (third step-embed row per layer; ring 4,142,208). PI bytes per token: 8,272,128 (g3l2), 11,029,504 (g4l2), 8,284,416 (g3l3), 13,786,880 (g5l2).
Transfers per case (128 steps x 2G): 768 / 1024 / 768 / 1280.

## Trace buffers
Unchanged: main 16,384 events + ISR 2,048 events x 8 B = 147,456 B (`memalign` 64). v5 captures held about 1.6k main events and under 20 ISR events in the 4-token window; g5l2 (80 layer-passes in the window)
scales that to roughly 3k, so no overflow is expected (`dropped=0` is a verifier requirement; not measured here). Steady logits buffers (3 x 32,768 B = 98,304 B) as in v5.

## RDRAM (ANALYTIC; the ROM emits the measured high-water)
Limit compiled in: 8,357,228 B (owner stretch tier) for every build. The ROM fails a case above it, the verifier fails at >= limit and reports `rdram_over_strict_bytes` (peak - 7,597,480).
Prediction = v5 F1344 measured peak (p5_steady 7,660,800 / hold_steady 7,759,328, v5 results note) + static state growth (`extra_state_bytes`: KV cache, norms, per-layer matrix tables, step rows):

| build | growth over v5 | p5_steady | p5_sd8_hold_steady | vs 8,357,228 | over 7,597,480 by (steady / hold) |
|---|---|---|---|---|---|
| g3l2 | 0 | 7,660,800 | 7,759,328 | fits | 63,320 / 161,848 (same as v5 F1344) |
| g4l2 | 90,448 | 7,751,248 | 7,849,776 | fits | 153,768 / 252,296 |
| g3l3 | 12,288 | 7,673,088 | 7,771,616 | fits | 75,608 / 174,136 |
| g5l2 | 180,896 | 7,841,696 | 7,940,224 | fits (417,004 B headroom) | 244,216 / 342,744 |

The builder's conservative live-asset estimate (not a high-water prediction) is 7.09 / 7.18 / 7.11 / 7.27 MB, all below the limit.
Expect every build to exceed the strict 7,597,480 B tier by 63-343 KB (v5 F1344 already did) and none to exceed the stretch tier.

## Session wall time (ANALYTIC)
`estimated_session_seconds` in each manifest: g3l2 251 s, g4l2 305 s, g3l3 332 s, g5l2 359 s, all under 900 s
(60 s boot/init + 15 s per case + 128 tokens x max(2G x 93.47 ms PI bound, 2GR x 50 ms compute bound) x 1.05).
Runner limits unchanged (`--session-limit` <= 900 s, capture budget <= 780 s). Measured wall time is unknown until the console runs.

## Tests (host)
- `python3 -m pytest experiments/t64_quality/test_heldout_x5_v6.py -q` -> `25 passed`.
- C schedule tests (`test_x5v6_sched.c`, compiled per shape with `-DX5V6_G -DX5V6_R`; pytest runs all four, and I ran them directly):
  `x5v6 schedule tests: PASS (G=3 R=2)`, `(G=4 R=2)`, `(G=3 R=3)`, `(G=5 R=2)`. Contents: random ISR/poll interleavings incl. `sd8_hold` and ISR calls inside conditions; the load-2Gt+2 hold test
  (generalized from 6t+2); new `test_slot_integrity_exactly_once` (every load issued exactly once and in order; at each DMA start the slot's previous occupant has retired its R-th pass; final state clean).
  Mutation check: with `ring_slot_free` forced true the new test aborts (`occ_left[sl] == 0` in `dma_start`), so it detects a slot overwrite.
- Verifier tests: steady 4-token traces for all four (G, R) shapes pass the invariants (pass->load map, one last pass per load, 4*2GR PASS_BEG, 4*2G PI_ISSUE); a G=5 trace fails when analyzed with the default 3x2 shape;
  two-case v6 manifest capture contract with the strict-tier overshoot report; builder patch exact-once guard; section-extension identity (layers 0-5, step rows 0-11); session estimate < 900 s; v5 reference tokens match v5's `expected.json`.

## Exact HIL commands (not run; the operator runs them under the SC64 lock after freezing predictions)
```
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
B=/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6
python3 scripts/run_heldout_x5_v6_physical.py --build $B/build_r1/g3l2 --output $B/captures/<session>_g3l2 --wait-lock 600
python3 scripts/run_heldout_x5_v6_physical.py --build $B/build_r1/g4l2 --output $B/captures/<session>_g4l2 --wait-lock 600
python3 scripts/run_heldout_x5_v6_physical.py --build $B/build_r1/g3l3 --output $B/captures/<session>_g3l3 --wait-lock 600
python3 scripts/run_heldout_x5_v6_physical.py --build $B/build_r1/g5l2 --output $B/captures/<session>_g5l2 --wait-lock 600
```
Offline re-verify: `python3 experiments/t64_quality/verify_heldout_x5_v6.py --capture <dir> --build $B/build_r1/<build>`.

## Not done / caveats
- No physical run; every RDRAM and session-time figure is ANALYTIC. Trace-buffer sufficiency for G=5 is an estimate.
- g3l2 is not byte-identical to the v5 F1344 ROM (different case list, strings, ROM title, DFS asset names `x5v6_core_<g>.bin`); it runs the identical schedule, and its host oracle equals v5's at all four positions.
- ROM title is `T64 X5v6 F1344 G<G>R<R>` (fits the 20-char header field).
- For g3l3 the group-major step-row assignment differs from g3l2's for groups 1-2 (rows 0-11 are v5's, rows 12-17 are new draws); weights are synthetic and timing is unaffected.
- The build output path must not contain spaces (make); a scratch build under `/Volumes/NVM/AI Agent Runtime/tmp/...` fails. The builds use `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/`.
