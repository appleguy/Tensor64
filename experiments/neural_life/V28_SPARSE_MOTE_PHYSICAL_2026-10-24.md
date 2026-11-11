# Neural Life V28: exact sparse particle afterglow, +81.5% physical throughput

**2026-10-24 | MEASURED-PHYS | isolated branch `agent/life-v28-cpu-mote`**. Source checkout: `/Volumes/NVM/Tensor64-Private/working/neural-life-v28-cpu-mote-20261024`. The physical N64 + Expansion Pak + SC64 console was reserved, used in one guarded, bounded session, then automatically **parked and released**. Canonical Tensor64 and frozen Tick/Sum data remain untouched. Final display target is owner-requested **512×480i**; USB logs do not independently prove TV synchronization.

## CPU performance defect found

The old `LIFE,PROFILE,macro_ticks_per_frame` label includes much more than the fixed 32×32 Gray–Scott/neural update. Every third display iteration `sim_step()` calls `update_motes()`, which previously **cleared the entire 122,880-element density array and decayed the entire 122,880-element afterglow array**. Each pass updates 768 particle positions. Doubling the biological field from V25 256×240 to V26/V27 512×240 therefore increased macro-stage runtime even though the neural grid and weight count stayed 32×32 and 1,040 weights.

Instrumentation `LIFE_CPU_PHASE_PROFILE=1` splits chemical/neural, snapshot, clear, particle movement and decay without pretending per-tile RSP occupancy is independently measured.

## Exact implemented options

- `LIFE_MOTE_SPARSE_CLEAR=1`: Maintain at most 768 `uint32_t` indices of distinct density destinations; erase **only last update's touched cells** before moving the particles. The density remains exactly the same as the full-field memset, including multiple deposits at one cell, saturation and zero-density reactivation. This costs 3,072 bytes of extra list storage plus counters.
- `LIFE_MOTE_ACTIVE_LIST=1` implies sparse clearing. Keep each nonzero trail cell in an active list, add new touched cells exactly once, decay only those entries, and evict a cell when both the new trail and its density reach zero. The inactive pixels are always exactly zero and never need recomputation. The static worst-case list has capacity for **every 122,880-cell pixel** (491,520 bytes) and uses 122,880 flag bytes, plus touched list ~3 KiB. The extra ~617 KiB is a meaningful RDRAM coexistence cost; do not assume it is acceptable in a simultaneously resident LM/graphics product without capacity accounting.
- `life_mote_sparse.h` is a pure C algorithm with no N64 SDK dependencies, so it can be tested on the host. The source preserves baseline options default OFF. No approximation, particle-rate reduction, reduced chemistry cadence, or change to the RSP fine-cell kernel.
- Host compiled-native oracle `test_v28_motes.py` compares dense, touched-only, and touched+active algorithms for **640 consecutive 512×240 full-field macro updates**, under deterministic spatially dispersed and duplicate deposits, with byte-for-byte density and trail equality and out-of-bounds guards. The complete Neural Life test suite passes.

## Matched original-N64 evidence

**Build:** 512×240 independent fine biology (122,880 cells), 512×480i RGB5551 single framebuffer, 10 bands per generation, actual 8-lane RSP vector update, neural/Gray–Scott macro cadence 3, 768 particles, fixed radial seed profile 1, exact light-row cache enabled, `LIFE_CPU_PHASE_PROFILE=1` in all compared variants. Each ROM was compiled with its own directory and SHA, and physical records include raw time-stamped USB, upload receipt, aggregate CP0 Count and CPU phase breakdown. `run_v28_cpu_physical.py` SHA-pins ROMs and uses the canonical console lock/park protocol.

**Checked candidate:** SHA `dfacc0e5cb7bb7aaa302efb329e38c4c023d4ee79d6383fe369aed9e6a5dcb2b`, numerical RSP/CPU oracle full generations 0 and 1: **240 tiles, 122,880 cells, zero mismatches each** (245,760 checked cell positions). No guest crashes or RSP failures. The host algorithm test, not the RSP oracle, establishes **mote numerical exactness**.

Paired control runs bracket the active-list runs, with a touched-clear-only arm isolating part of the benefit:

| Physical measure | Dense control (mean 2 arms) | Touched clear only | Active afterglow + clear (mean 2 arms) |
| --- | ---: | ---: | ---: |
| **Display iterations/s**, USB time | **8.08330** | 8.53687 | **14.67217 (+81.512%)** |
| **Complete generations/s** (10 bands) | **0.80833** | 0.85369 | **1.46722** |
| CPU macro Count ticks/display iteration | 3,656,630 | 3,580,527 | **1,287,209 (-64.798%)** |
| CPU texture Count ticks/display iteration | 1,158,555 | 926,797 | **926,299 (-20.047%)** |
| RSP stage incl CPU tile pack/scatter ticks/iteration | 527,221 | 529,109 | 537,099 |
| CPU framebuffer paint/flush ticks/iteration | 444,603 | 443,093 | 432,172 |

The **69-second** active-list run sustained 14.6744 display iterations/s across frames 24→984. Its 24-second replicate sustained 14.6699. Control before and after measured 8.0831 and 8.0835. No confidence interval is claimed from these short samples. The 480i VI and true optical picture still need human confirmation.

**Mechanism, medians per macro model update:** dense control afterglow ~7,326,700 Count ticks versus active list ~412,000 ticks (**94.4% less**); full density clear ~269,000 versus sparse clear ~28,000. Neural/chemistry remains ~3,125,000 ticks per update and dominates CPU after the change. Approximately 3,100 out of 122,880 fine pixels (~2.5%) carry an active trail in mature captures, consistent with the sparse-list win. This is measured for current 768-mote dynamics; different seed distributions, much larger mote counts or long-term coverage could change active occupancy.

**Exact evidence folder:** `/Volumes/NVM/Tensor64-Private/working/neural-life-v28-cpu-mote-physical-20261024/`. Its `meta.json` reports `passed_console_parked_on_teardown`; arms `0_checked`, `1_control`, `2_sparse`, `3_active`, `4_active`, `5_control` contain logs and per-arm JSON. Checked and production ROM SHA identities are in the same manifest; do not infer that the screenshot was seen.

## New CPU priorities

1. **32×32 INT8 neural path**: 18→40→8, 1,040 signed INT8 weights, sparse routing one in every four cells; original code accumulates the first layer in a strided `life_w1[j][h]` access for each `h`. A `j`-major loop with 40 contiguous per-j weights and an `int32_t acc[40]` may improve cache and instruction scheduling with integer accumulations in the same j order. The second layer's `life_w2[h][c]` already has contiguous c; loop reordering can retain the same per-output floating-point accumulation order if each c is updated in increasing h. Preserve Q7 input quantization, biases, ReLU and Gray–Scott exactness. Test native numerical equality and matched physical before promoting.
2. **Texture stage**: currently ~926k Count ticks per display iteration, still substantial; high ROI may require moving CI8 synthesis or RGB5551 palette expansion to another engine, not only loop-level arithmetic.
3. **CPU/RSP packet preparation**: physical V27 512x480i reports per 64×8 tile submit ~2,117 Count ticks, CPU pack ~13,410, post-pack join ~893 and CPU scatter ~5,135. This is ~96.4% of the aggregate measured 536,410 fine-stage ticks/iteration at 24 tiles; precise independent RSP/DMEM DMA busy is **UNKNOWN**. Read the new Tick physical-window extraction before claiming the RSP has exploitable idle slots.

## What could move to fresh RSP microcode

**Near term, highest potential:** offload the neural model's quantized 18×40→40×8 matrix operations. Input quantization, teacher Gray–Scott state and float blend remain CPU initially. An RSP VU batch that processes eight selected cells in parallel could reuse ~1.0 KiB of INT8 weights and small Q inputs in 4 KiB DMEM. It needs numeric tests for accumulator scaling, bias/ReLU/fixed-point output, saturation and recurrent model drift. The RSP does not offer VR4300-style floating point or scalar multiply/divide, so moving all float chemistry over without quantization/training would be impractical; convert only the integer-dominant block first. Overlay handoff with current 8-lane fine update must be benchmarked, not assumed free.

**Graphics throughput candidate:** offload CI8→RGB5551/480i expansion to RDP: tile 64×32 CI8 data (2,048B) plus 512B TLUT fits TMEM with margin. It would replace CPU's ~432k paint/flush ticks per display iteration and potentially share texture DMA differently. However the RSPQ overlay controls graphics commands and the fine vector microcode already requires the SP: overlay transitions, RDP synchronization, framebuffer cache invalidation and status/cursor compositing are currently unproven. End-to-end A/B is mandatory. TMEM utilization is currently near zero in CPU-painted V28; spare TMEM does **not** imply free CPU cycles.

**Longer-term:** move some CI8 index synthesis or fine-cell halo gathering to a redesign of the RSP tile ABI. The current 64×8 fine overlay DMEM occupies **4,040/4,096B**, leaving ~56B, so extra buffers cannot be grafted onto it. New compact byte-halo transfers (potential SP DMA strided blocks), a separate overlay, or batched pipeline need custom layout and independent hardware gates. The basic 8-lane SIMD fine-cell rule is already vectorized.

**Low ROI now:** standalone RSP afterglow pass, because the CPU's active-list trail is only ~0.41M ticks once every third display iteration and a new SP DMA+overlay could be slower. The VR4300 CPU has no general superscalar second issue slot. RSP scalar/vector dual execution is possible where independent instructions permit, but V22's previous integrated optimized vector issue yielded only ~0.13% fine-stage gain in an isolated test and unsafe scheduling broke exactness. Don't assume unused pairing slots are a measurable speed reservoir.

Reference architecture: Nintendo's programming guide at https://ultra64.ca/files/documentation/online-manuals/man-v5-2/allman52/pro-man/pro03/03-03.htm and RSP programmer guide notes the separate 4 KiB IMEM/DMEM and SU/VU pairing. Measured workload data above is repository-owned, not imported from these docs.

## Tick grounding

The new optional Tick generic resource-DAG implementation is on independent branch `agent/life-tick-general-resources`, commit `fb6dbc84`, and has been sent to the `t64-codesign` Claude Herdr lead. Its `life_physical_profile.py` extension now ingests SHA-matched physical raw USB and extracts V27 and V28 stage observations, including CPU substage splits and paired V28 control/optimized deltas, **without pretending to know standalone RSP service time**. The V27 pipeline windows sum to 21,555 ticks/tile ×24 tiles/display = 517,320 Count ticks/display, explaining **96.44%** of the independently measured 536,410-tick fine-stage bucket. The 893-tick join cannot be disaggregated into RSP wait and CPU result-cache invalidation from present logs.

## Qualification

**Promote to next development candidate:** `LIFE_MOTE_SPARSE_CLEAR=1 LIFE_MOTE_ACTIVE_LIST=1` (plus V25 exact light cache), retaining all original update semantics. Keep flags default-OFF for audit/rollback. Hold a separate RDRAM capacity gate before simultaneous LLM + Neural Life residency. The user specified eventual 480i; the code and physical USB verified that video mode is configured, not that the owner's TV accepts it.
