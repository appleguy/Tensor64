# L1 Tick · PI performance contract

## L1 architecture input

Read the export sidecar with `json.load` and pass its `architecture` document together with `config` to `l1_r1.simulate_document`. A standalone document from `python -m trainer_core.l1.architecture` is also valid for planning. Include `trainer_core/__init__.py`, `trainer_core/l1/__init__.py` and `trainer_core/l1/architecture.py` in standalone R1 simulator source archives. None import PyTorch. Earlier frozen shape studies retain their original CLI and setup.

```python
import json
from pathlib import Path
from codesign.event_sim import l1_r1, l1_tick

meta = json.loads(Path("parent.t64.json").read_bytes())
plan = l1_tick.Config(shape="deep512", adapters="both", gemv_mmac=200)
estimate, schedule, graph = l1_r1.simulate_document(
    meta["architecture"], plan, identity=meta["config"]
)
print(estimate["model"]["architecture_sha256"], estimate["wall_ms"])
```

The example sets a target arithmetic service rate. It does not establish physical throughput. Read the PI profile and service assumptions in the output. The program checks 18 separate histories, three pass-local E rereads and projection counts. Tick schedules weight transfers, RSP work, CPU work, contention, reuse and selected hardware prices. The logical digest does not identify a particular checkpoint, precision, route trace or physical plan. Retain those identifiers separately.

**Use PI Domain 1 LAT/PWD/PGS/RLS = 5/3/15/0 on the adopted E3fix cartridge (JED prefix ceea59df).** Use 5/4/15/0 on stock gateware. Identify the hardware independently. Never infer it from successful register writes. Unknown gateware gets no fast-profile qualification. Preserve this setting in every performance ROM, including after SD/library calls. Intentional controls must have their own result label. RI/RDRAM timing is separate.

| Cart | Observed basis | Decision |
|---|---|---|
| E3fix | Adopted soak H, clean 22.86 decimal MB/s, repeated Pebble d3-sr runs | Default Tick profile `e3fix` |
| E3fix 5/3/15/0, warm L1 V3 boot | [5B real routes, PI only](../../benchmarks/n64/l1_boot_probe/l1-boot-check-20261212.md), six 13,737,984 B bursts at 22.921–22.923 MB/s, two complete payload checks | Keep 22.86, no SD or SP concurrency inference |
| Stock | Clean 19.46 MB/s. E3fix's PWD3 corrupted 42,817 words in the stock comparison and failed Pebble initialization | Explicit `stock` |
| Stock 5/5/15/1 | ~14.82 MB/s | Explicit `control` only |
| PWD2 on E3fix | Corrupt payload at multiple transfer sizes | Excluded |

Physical evidence with ROM and capture locators in the [E3fix bisect and adoption record](../../docs/research_notes/2026-12-08_sc64_e3_boot_bisect_plan.md#4-receipts) (measurement table immediately before section 4), [stock sweep](../../docs/research_notes/2026-10-24_fast_pi_soak_v1.md) and [stock timing fit](../../docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md). E3fix sweep F uses 68,845,637 CPU Count ticks per 32 MiB at **46.875 MHz**, 22.846 MB/s. 62.5 MHz would falsely suggest 30.5 MB/s. Workspace source `research/pebble-spec-k2-20261209/roofline-v2-and-clock-correction-20261209.md` also records a different Pebble replay at roughly 22 MB/s. These measurements do not certify an L1 ROM, other cartridges or other gateware.

For future hardware captures record ROM, cart and gateware hashes. Drain both IO_BUSY and DMA_BUSY before setting fields, guard against interrupts that start PI, and verify masked fields. Retain failures, raw timings and exact data checks. Pass an independently collected record to `codesign.event_sim.l1_pi.check_readbacks(record, profile)`. It requires gateware identity, decoded entry, after_sd, timed_start and timed_end arrays, exact_compare, pi_error and median_ticks_64k_idle. The ±8% isolated-transfer sanity check is a proposed regression alarm. It is not a confidence interval or a substitute for comparing the payload. This host function does not touch ROM or enforce a hardware build gate.

## PI history and scope of qualification

The L1 simulator defaults to `e3fix` at exactly **22,860,000 B/s**, the rounded soak H rate. `e3fix_sweep` preserves the raw sweep F ratio for replication. This is a simulation assumption. No flash state is inferred. Decimal rates below use 46.875 MHz CPU Count. Each tuple is LAT/PWD/PGS/RLS, in that order. Keep adding entries with gateware, tuple, payload, integrity method, clock, rate and test scope. Preserve the older observations.

| Evidence | Assumed or recorded gateware and fields | MB/s | Test level and use |
|---|---|---:|---|
| Oct 22–24 and Nov 10 controls | pre-E3 stock family 5/5/15/1 | 14.79–14.82 | Interleaved comparison, alignment sweep and multi-size fit. Explicit `control`. A similar rate alone does not identify firmware |
| Same stock campaign | stock family 5/4/15/0 | 19.46 | 1.125 GiB cumulative clean at candidate plus size, stress and alignment checks. `stock` uses Nov affine fit |
| Dec 8 comparison | stock 5/3/15/0 | ~22.86 | **Unsafe**. 42,817 bad words, Pebble init failed |
| Dec 8 E3fix soak H | ceea59df 5/5/15/1 and 5/4/15/0 | 14.753 / 19.304 | Clean controls, 32 MiB per setting. PWD4 Pebble completed. Separate from Nov fit |
| E3fix F, H and P | ceea59df 5/3/15/0 | 22.846 / 22.862 | Clean H (21 configurations ×32 MiB), P control and two Pebble d3-sr executions at 924.606 and 924.608 ms. Other replay around 22. No full L1 run |
| E3fix P | same 5/2/15/0 | ~28 apparent | All 8,388,608 words bad per 32 MiB, multiple DMA sizes and shifted start. Excluded |
| Dec 9 alternatives | E4 unresolved after boot procedure correction. E5–E7 5/2/15/0 | ~28 apparent | Still corrupt. E7 lost 8,385,092 words, PWD3 control clean. No upgrade |
| Dec 11 suite | cartridge identity unassumed, 64/18/7/3 | 5.267 | 262,144 B / 2,333,012 ticks, physical stock **RDRAM** comparison. Never substitute as the fast PI rate |

Workspace evidence relative to Tensor64 root includes `research/pebble-gateware-e4-20261209/E4-E5-E6-result-20261209.md`, `E7-result-20261209.md` there and `research/n64-rdram-console-suite-20261211/stock-suite-verification-20261211.md`. Historical lane results keep their recorded profile. Only L1 Tick defaults change here.

## Decode-step model

Run from repository root with a new trace path.

```sh
python3 -B -m codesign.event_sim.l1_tick --config '{"shape":"deep512","adapters":"both"}' --trace l1-trace-20261211.json
python3 -B -m unittest codesign.event_sim.test_l1_pi codesign.event_sim.test_l1_tick codesign.event_sim.test_resource_frontier codesign.event_sim.test_resource_dag
```

Use `--readbacks PATH` to require the hardware record check described above. Without a record the run is hypothetical. JSON includes exact configuration, profile, local calibration digests, packed payloads, live allocation, Count ticks, resource occupancy, critical path (one tie resolution) and service removal by rescheduling. The Chrome trace marks critical events and PI release dependencies. Frontier scheduling is opt-in and preserves the reference declaration order. Removal deltas freeze overlap charges and are nonadditive.

**Analytic layout.** Shapes are (stems, letters, experts per letter, width) in `SHAPES`. Each has three passes and one coda. `base` is the four-letter sparse reference. `deep512` uses five letters, each choosing two of 29. Adapters `last` or `both` add per-letter rank-64 branches on the last or last two passes. `fork` ties their inputs. Move coda Q and O to PI when needed. Weight storage uses 1,032 B per 32×64 tile and panel-local scales, with descriptor and program slack charged against the remaining ROM. Memory sizes are planning envelopes. Two full RDRAM banks alternate, with generation release after the whole prior SP command. No predicted expert hits. A second output waits for capacity before overwriting an unconverted output two commands earlier. Two outstanding command slots, one active SP command at a time. The two experts may interleave their gate/up panels before downs, keeping whole-vector scales. Static streams may prefetch. Default dynamic streams wait for post-attention routing. `early_route` changes the model. Append a distinct K/V slot per application. Paired queries reuse a KV tile. Full 128-position planes are scanned even for shorter prefixes. Softmax uses the live length.

**Price provenance.** CPU fits in [whole numerics](../tick_e2e/cpu_whole_numerics_calibration.json), [softmax](../tick_e2e/softmax_weight_calibration.json), [sampling](../tick_e2e/sampler_calibration.json) and [halted paging](../tick_e2e/imem_paging.py) transfer probe behavior. F1152 extrapolates and 3,072 B overlays are hypothetical. Use 120.66 MMAC/s inclusive GEMV from workspace `research/c2k-enhancement-20261210/c2k-rsp-kernel-headroom-20261210/`. Take the slower of compute and SP service after charging the first fill once. SP DMA uses an assumed 12 Count ticks/command plus 290 MB/s, aggregated by panel. K/V costs 0.475/0.719 RSP clocks/MAC are instruction proxies. See [CPU path](../../docs/research_notes/2026-11-17_cpu_data_path_probe.md), [sector probe](../../docs/research_notes/2026-10-17_sd_measured_v1.md) and [integrity study](../../docs/research_notes/2026-10-24_fast_pi_per_pack_check_console_v1.md). Default eight synchronous 793 µs sector misses hold both PI and CPU. Optional `integrity` adds a speculative 64 RSP clocks/tile and CPU scale check. CPU issuance (300 ticks), cache handling, router (10 MMAC/s), bridge, embedding, mixture and Engram scalar work are explicit guesses. One contention replay charges 3.69% PI and 5.8% SP only on their first schedule's simultaneous ticks. These stress penalties came from different experiments, including workspace `research/c2k-enhancement-20261210/n64-opt-memory-20261210/`. They are sensitivities.

**SIM-UNVALIDATED.** One complete decode graph through sampling. No instruction-level issue or hazard proof, microcode fit, numeric execution, calibrated per-bank RI arbitration, CPU cache simulator, per-tile bus bursts, VI/UI interference, SD tails, OS boot, prompt prefill or sustained-generation model. `cold` adds pinned payload service only. CPU contention and short transfers deserve direct physical validation on the intended cart with the actual driver, paging, quantization and UI. Record forced and natural routes, active masters, integrity, high-water and median/tail separately. No speed or quality guarantee.

### R1 attention on the GQAX bridge image

Use `codesign.event_sim.l1_gqa_bridge.simulate()` to reserve each four-KV
group on CPU and RSP. Compare `scalar`, `scale64`, `exp2`, and `both` at
128 positions. Each price uses 48 observations from two boots with one
linked binary. The isolated and `burst=True` cases use different cells.
The burst includes the effect of one 66,048-byte transfer. Issue and
drain stay out of the price because the outer simulator owns PI. The
burst profile cannot be combined with the contention multiplier.

For lengths 1 through 128 set config.positions and choose `prefix_fixed`
or `prefix_trim`. Both use the optimized CPU bridge. The first retains
full RSP traffic, while the second moves ceil(n/8) K tiles, packs two
score rows by using a skip transfer and reads 8*n bytes in each of
eight V blocks. Both reserve the full cache. Prefix service uses just
two observations of one input per length. Every fourth length uses
an arithmetic stress case. Use the repeated full-length sample for
throughput estimates. Never sum the prefix and full-length gains.
Per-group SP time is a containment check on bandwidth. Its placement
within the group remains an estimate. This profile uses the V10 schedule
and omits the C13 correction, linker effects and SD qualification.
