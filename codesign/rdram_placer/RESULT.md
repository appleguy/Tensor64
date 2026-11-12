Done: b-7bk.5.2 v2 ledger and b-7bk.5.7 source-bound HiGHS integration: 990/999 complete interval rows, UNACCOUNTED 0; separate MEASURED-PHYS post-start stack paint 14,704 B (proxy lower bound, unmatched ELF).
Changed: fail-closed per-row residency criteria, policy-based HiGHS SC64 tokenizer choice, deployment_layout_v2 pinned-region validation and emitted maps/link assertions; two reproducible guarded relinks yield byte-identical physically measured ROMs, with heap suballocations explicitly unplaced.
Verify: UV_CACHE_DIR=/Volumes/NVM/AI_Agent_Runtime/tmp/rdram-placer-uv-cache uv run --no-project --python /opt/homebrew/bin/python3.12 --with pytest --with highspy --with jsonschema python3 -m pytest codesign/rdram_placer benchmarks/n64/g3_champ16k_runtime_v1/test_rdram_ledger.py benchmarks/n64/g3_champ16k_runtime_v1/test_visitor_cart_layout.py -q (43 passed, 26 subtests); then use codesign/rdram_placer/visitor_layout_v2/relink.sh for baseline and solved source builds (both SHA matched).
Measured: baseline 7,830,992 B (93.3527% 8 MiB), 851.684888 ms/token vs cart 7,540,144 B (89.8855%), 852.200819 ms/token; freed 290,848 B, 64/64 identical token IDs; SIM PI decode trace-shape replay 0.045245667 ms/token; Ares launched but did not yield token parity telemetry.
Next: tensor64-lead console A/B with prompt Hello and original verified SD bank: baseline ROM dd64ccd544dd7a9d1c5c98e765a6d20831b14601f73fcafbdb716361e4992842 and solved ROM 57e20485ec7eb92518f84397af4535d164d390f2f5709282cd5e85d89dbaeec4; use run_visitor_physical.py, require 64 exact token IDs, wall_ticks -> ms/token, high-water and matched stack paint, then instrument heap/DMA lease addresses.

---

Historical 2026-11-10 placer research result (preserved):

# b-7bk.5.8 research → b-7bk.5.7 deterministic RDRAM placer

Integration: t64-hw-sonnet / tensor64-lead. Implementation and primary-source research by ChatGPT Web. All code changes are confined to `codesign/rdram_placer/`. This is an **experimental placement preview**, not a runtime relocation plan or an N64 hardware result.

## What landed

1. `optimize.solve` accepts optional `excluded_ranges` entries of the form `{id, tier, offset_bytes, size_bytes}` (extra provenance fields accepted). Strict validation checks tier, integral/positive coordinates, non-bool integers and in-tier bounds. Each object on the matching tier must lie wholly before or wholly after each excluded half-open address interval, regardless of its lifetime. The existing HiGHS MILP proves feasibility/optimality under these constraints; no greedy address repair is used.
2. `export_layout.generate` derives exclusions directly from the layout-v2 template's `tiers[].excluded_ranges` so a forbidden SC64 USB/save interval can never be silently omitted by a caller. A supplied exclusion list must match the template. Windows beyond a deliberately smaller solver tier capacity are omitted; crossing windows are clipped to that solver capacity.
3. The per-phase constraint loop now respects the declared phase order instead of iterating a hash-ordered set. New tests exercise safe packing around holes, fixed-offset collisions, infeasibility from fragmentation, invalid ranges, template plumbing, a smaller cart capacity, and address stability for repeated identical inputs.
4. Existing policy treatment is *not* rewritten: `test_fixed_stack_above_policy_extent_and_alias_collision` deliberately permits the physical stack at 0x807f0000 with a smaller live-byte RDRAM budget. The separate v2 design says the policy should also bound address extent. Reconciling that mismatch requires measured linker/runtime ownership, not an accidental change to existing placement semantics.

## Current formulation and gaps

- **Already implemented:** HiGHS mixed-integer program, tier-selection binary `x[i,t]`, aligned integer address `q[i,t]*alignment`, pinned/fixed offsets, pairwise disjunction for simultaneously live RDRAM objects and all persistent cartridge objects, phase-budget inequalities, serial PI service or supplied multi-resource event-DAG makespan, explicit PI ring slot holds, deterministic earliest-event-schedule reconstruction, and lexicographic *objectives* (primary time, streamed bytes, sum of offsets). `optimize_modes` compares explicitly provided one-/two-slot variants. This is substantially beyond plain knapsack or greedy bump allocation.
- **Not yet justified by evidence:** the correctness of user-supplied phase sets, true allocator/ELF relocation semantics, actual last-consumer/drain times, independently modeled CPU/RSP/cache interactions and runtime bank ownership. Equal-cost offset permutations still have no explicitly canonical, per-object lexicographic tie-break; current one-thread seeded HiGHS plus stable constraint insertion gives observed repeatability, not a universal cross-version guarantee.
- **After this change:** excluded physical address ranges are hard solver constraints (not merely post-solve `E_EXCLUDED`). **Still missing:** bank-crossing/alias placement constraints backed by hardware evidence; I-cache *conflict optimization* (the v2 checker audits reports, not the optimizer); SP DMA slot occupancy and 4 KiB DMEM/IMEM packing in this two-tier solver; coupled PI/SP/SD buffer counts and transfer timing; actual ELF/ROM image provenance; explicit strict policy *address-extent* interpretation for fixed stack allocations. `alignment_bytes` is a positive integer in the solver, whereas the v2 checker also requires power-of-two alignment.
- **Where CP-SAT can win:** optional tier/slot assignments combined with temporal intervals, 2D time/address no-overlap, many forbidden windows and bank predicates, or integrated resource/memory scheduling. Model RDRAM conflicts as disjointness of same-tier physical address intervals whenever lifetimes overlap, SP/PI queue slots as capacity-limited intervals, and optional mode/tier choices as reified constraints. Minimize critical path first, then streamed bytes and address extent; request a certified bound/gap. **Do not presume CP-SAT beats the existing HiGHS MILP** for a small, mostly linear static residency problem; benchmark both on identical fixtures and declared event assumptions.

## Ranked method decisions (published methods and primary implementations)

| Rank | Method | Decision | Reason / implementation target |
| ---: | --- | --- | --- |
| 1 | **Exact exclusion-aware address packing** with per-tier holes and alignment | **ADOPT, implemented** | Prevents allocating ROM image into known SC64 USB/tail reservations; a checker-only rejection wastes otherwise feasible solves. Based on layout-v2's reservation contract and the same MILP disjunction already used for live-buffer conflicts. |
| 2 | **Profile-guided scratchpad ILP + lifetime interference graph** | **ADOPT, retain** | Avissar/Barua/Stewart show profile-guided 0/1 ILP for heterogeneous scratchpads and sharing stack slots across disjoint lifetimes. Existing HiGHS already captures tier choice and conflicts; obtain trustworthy live ranges from trace/ELF rather than replace the solver. Simple interval-graph coloring alone does **not** model variable byte sizes, holes, alignment, or tier choice. |
| 3 | **ELF/linker-map accounting and linker overlays** | **ADOPT next** | `ld -Map` exposes symbol/section address extents; `OVERLAY` gives shared VMAs with distinct load addresses and an explicit runtime overlay manager. Feed these as fixed regions, lifetimes, backing costs, and exclusions, with no production linker injection until source-bound checks pass. |
| 4 | **PI/SP DMA ping-pong occupancy and slot-size search** | **ADOPT next** | libdragon documents async PI transfers with `dma_wait` and RSP queue async DMEM DMAs. Present PI ring modes are *explicit inputs*, not a general automatic buffer-count solver; extend to SP/DMEM and prefetch/consumer retirement. Budget each concurrent slot and alignment/padding separately. |
| 5 | **OR-Tools CP-SAT optional intervals / no-overlap / reified constraints** | **LATER** | Higher expressiveness for coupled buffer placement and multi-engine scheduling; compare certified bound/gap, optimality, and runtime against HiGHS on realistic workloads before introducing a dependency. |
| 6 | **Pettis–Hansen layout, ext-TSP, BOLT, Propeller** | **LATER (concepts only)** | Use call/edge profiles and VR4300 direct-mapped 16 KiB I-cache indexing to cluster hot functions and penalize colliding congruence classes; BOLT/Propeller are reference implementations, **not a ready-to-run N64 MIPS ROM relinker**. Retain checker of whole-function conflicts; do not assert cycle savings without console measurements. |
| 7 | **libdragon RSP overlays + GNU ld OVERLAY** | **LATER** | libdragon `rspq_overlay_register` and queue mechanics show practical IMEM/DMEM swapping. Encode load/drain, backing RDRAM, cache coherency and exclusive lifetimes before reusing IMEM. No implicit inference from function-name phases. |
| 8 | **Greedy TFLM/TVM memory planner as final arbiter** | **REJECT as sole allocator** | TFLM's `GreedyMemoryPlanner` reuses arena slots; TVM USMP offers greedy-by-size/conflicts and hill-climb. Useful for warm starts/baselines and visibility, but neither is a substitute for hard exclusions, exact address packing, provenance and provable infeasibility. |
| 9 | **Knapsack-only resident selection / blind page or code packing** | **REJECT** | Ignores byte-level fragmentation, aliased live ranges, excluded cart windows, load/consume overlap, alignment and I-cache collisions; likely to generate physically unusable maps. |

### Opened primary sources

1. Avissar, Barua & Stewart (2002), *An Optimal Memory Allocation Scheme for Scratch-Pad-Based Embedded Systems*, ACM TECS 1(1):6–26: https://user.eng.umd.edu/~barua/avissar:TECS:2002.pdf (0/1 ILP, profile-derived placement, disjoint-lifetime stack reuse).
2. TensorFlow Lite Micro, memory management and **offline** head-buffer offsets: https://github.com/tensorflow/tflite-micro/blob/main/docs/memory_management.md (head/temp/tail arenas, fixed-offset offline memory plans, greedy reuse).
3. Apache TVM, USMP `GreedyBySize`, `GreedyByConflicts`, `HillClimb` API: https://apache.googlesource.com/tvm/+/fb43fc85774b4d1e65a8ce7451fb09d00e648c45/include/tvm/tir/usmp/algorithms.h (buffer conflict graph, greedy baselines).
4. Google OR-Tools, CP-SAT job-shop example: https://developers.google.com/optimization/scheduling/job_shop (`IntervalVar`, `AddNoOverlap`, event precedence). Reification: https://developers.google.com/optimization/cp/channeling.
5. GNU binutils `ld` documentation, link map: https://sourceware.org/binutils/docs/ld/Options.html ; output-section overlays: https://sourceware.org/binutils/docs/ld/Overlay-Description.html.
6. Pettis & Hansen, *Profile Guided Code Positioning*, PLDI 1990: https://doi.org/10.1145/93542.93550 ; LLVM BOLT ext-TSP and profile workflow: https://github.com/llvm/llvm-project/blob/main/bolt/README.md ; Shen et al., *Propeller*, Google Research: https://research.google/pubs/propeller-a-profile-guided-relinking-optimizer-for-warehouse-scale-applications/.
7. libdragon primary APIs: https://libdragon.dev/ref/group__dma.html (async PI, alignment and completion), https://libdragon.dev/ref/rspq_8h.html (RSP queue, overlays), https://libdragon.dev/ref/rspq_8c (RSP DMEM DMA slots and async semantics), https://libdragon.dev/ref/group__n64sys.html (cache-line coherency).
8. Tensor64's in-repo design contract: `codesign/LAYOUT_V2_DESIGN.md` sections “Tiers and ownership”, “Phase liveness and high-water rule”, “Mechanical checks”; schema `codesign/schemas/deployment_layout_v2.schema.json` and `codesign/rdram_placer/check_layout.py`.

## Reproduce / measured results

Run from the **repo root** (the host's default `python3` currently lacks `pytest` and `highspy`; use an isolated Python 3.12 environment, leaving the checkout's installed packages untouched):

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
UV_CACHE_DIR=/Volumes/NVM/AI_Agent_Runtime/tmp/rdram-placer-uv-cache uv run --no-project --python /opt/homebrew/bin/python3.12 --with pytest --with highspy --with jsonschema python3 -m pytest codesign/rdram_placer -q
git diff --check -- codesign/rdram_placer
# The commit is identifiable with:
git log -1 --format='%h %s' -- codesign/rdram_placer/optimize.py
```

- **Host test measurement:** baseline **28 passed, 18 subtests passed, 0.89 s**; final **32 passed, 23 subtests passed, 0.87 s** on Mac Pro in isolated Python 3.12; no physical N64 timings taken.
- **Synthetic regression:** two persistent 64 B cart objects, 64 B exclusion `[64,128)`, 256 B tier. Before constraints placements `(0,64)` **overlap the forbidden address**. After constraints `(0,128)`: **0 B** overlap; **128/256 B = 50.0%** live tier utilization; address extent **192 B** vs prior 128 B (expected safety-related fragmentation); both models **0.012746389333333333 ms/token** of *analytically extrapolated PI service*. No measured runtime speedup, and this 200 B synthetic transfer is outside the calibrated 64 KiB PI timing domain.
- **Template physical exclusions:** cart USB `[58,720,256,59,768,832)` B (1,048,576 B) and `image_save_tail` `[66,977,792,67,108,864)` B (131,072 B). These are policy reservations, not new board measurements.
- **Failure-mode tests:** overlapping fixed offset and insufficient contiguous space now raise `InfeasiblePlacement`, invalid range input raises `ValueError`, and an omitted template reservation is rejected. Identical input returns identical addresses in repeated tests; whole-model cross-HiGHS-version reproducibility is not proven.

## Next two placer slices

**Slice 1, next action: source-bound ELF/cart map + physical exclusions.** Parse the actual ROM/ELF map into fixed/pinned regions and canonical named excluded spans; check that the full set of allocated artifacts, linker symbols and PI windows is reconciled with `check_layout`. **Done when:** the real map's complete cart exclusions and all RDRAM owner extents are imported, checker `E_EXCLUDED`/overlap/extent constraints pass, and a fixture with a reserved-window collision fails in the solver before export.

**Slice 2: coupled PI/SP stage-slot and DMEM/IMEM lifetime placer.** Add resource-typed intervals for PI read, SP read/write, DMEM scratch and IMEM overlays; enumerate single/double buffer alternatives first, then test optional CP-SAT on the same event graph. **Done when:** overlap is only permitted after last-consumer/drain, every outstanding slot and byte is charged in its own tier, both HiGHS and CP-SAT agree on feasibility for a fixed small fixture, and candidate critical-path deltas are labeled analytic until physical confirmation.

## Five-line handoff

Changed: exclusion-aware HiGHS packing plus template-to-solver SC64 USB/tail safety, bounded-capacity clipping, deterministic phase iteration, and regression tests.
Ranked: ADOPT excluded windows, scratchpad MILP/lifetimes, ELF/overlays, DMA slot modeling; LATER CP-SAT, ext-TSP/I-cache, RSP overlays; REJECT greedy/knapsack-only final placements.
Verify: from repo root run the `uv run ... python3 -m pytest codesign/rdram_placer -q` command above; `git diff --check -- codesign/rdram_placer`.
Measured: 32 tests + 23 subtests passed (0.87 s); synthetic cart 128/256 B = 50.0%, 0 B forbidden overlap, 0.012746389333333333 analytic PI ms/token unchanged; no N64 hardware measurements.
Next: Slice 1 linker/ROM-map provenance and exclusion import (then Slice 2 PI/SP/IMEM lifetime/slot solver); committed on main as ChatGPT Web (resolve hash via `git log -1`).
