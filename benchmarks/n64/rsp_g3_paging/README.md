# G3 paired GEMV beyond IMEM: generic versus specialized pages

Beads b-rx1p.5. This implements a real production `ScaledGemv_Batch` consumer of the deterministic [IMEM placer](../rsp_imem_paging/pack/main.go), using the numerical and DMA body from [rsp_scaled_i4_paired.S](../g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S). The paged executable selects complete cached-input and wide-input matrix commands. Both pages do useful work; neither compatibility `Run`, dummy computation nor transfer-size filler is counted toward the code-size requirement.

**MEASURED-PHYS — accepted turn-3 pair:** both repeated console runs pass **1,024 calls per arm**, with zero numerical/guard errors and checksum **2188392130**. The isolated paged fixture run saves **3.342592 / 3.276843 ms** (nominal Count conversion). Turn 4 revalidates the unchanged captures with an explicit, hash-bound legacy counter policy; the original failed receipts remain preserved. See the [physical analysis and trained-token mapping](../../../docs/research_notes/rsp_imem_paging_turn4.md) for the fixture spread, exact schedule, counter diagnosis and limits.

**ARES — version-2 function only:** the hardened counter pair built from **c5753deb** passes **1,024 calls per arm**, strict endpoint arithmetic, zero legacy exceptions and unchanged exact outputs. Evidence is `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn4/ares-c5753deb/`. This checks function and instrumentation consistency, not physical timing.

## Decision and frozen turn-3 forecast

Choose **cached/wide specialization of paired INT4 GEMV**. Unrolling the remaining high-nibble loop alone fits in a single image, so **the baseline receives exactly the same unrolling**. The A/B measures specialization plus paging, with no unrolling benefit credited to paging. The production source remains unchanged; a deterministic source adapter extracts Batch and specializes only its cache-mode branches. This benchmark preserves the Batch ABI through a raw dispatcher rather than changing the trained runtime's default rspq integration.

The alternative GEMV-plus-attention image does not automatically save instruction transfers: installed rspq already uses a resident prefix and switches overlay suffixes at the coarse GEMV/attention boundaries. A new pager still needs those phase changes. Avoiding saved-state transfers could be a separate improvement, but that requires a different state-lifetime implementation and a measured cost; it receives no automatic credit here.

**SIM — frozen pre-console forecast, `estimate.py`, `turn3/sim_estimate.json`:** comparison is the GEMV contribution relative to the same-unroll control, not a measured full-token speedup or a subtraction from the trained ROM's headline time. The following default prediction assumes no CPU preparation overlap and no extra taken-branch penalty:

| Assumed exposed RSP cycles per removed scalar instruction | Net saving, current Tick halted fit | Net saving, v4 halted-apparatus sensitivity |
| --- | ---: | ---: |
| 0 | −0.318630 ms/token | −0.435200 ms/token |
| 0.5 | +0.057978 ms/token | −0.058592 ms/token |
| 1 | +0.434586 ms/token | +0.318016 ms/token |

The middle case is marginal and changes sign with the timing apparatus. Its Tick sample-extrema sensitivity is **−0.036342 to +0.139472 ms/token**; the v4 sensitivity is **−0.145158 to +0.029642 ms/token**. These are **SIM sensitivity ranges, not confidence intervals**. Candidate B's direct instruction-transfer saving is **SIM: 0 ms/token** because the existing suffix transitions remain. That forecast selected specialization for the console A/B. The accepted physical results and the updated conditional token mapping above supersede its unresolved sign question; the frozen prediction is retained for comparison.

**MEASURED-PHYS capture geometry / VENDOR-DOC schedule reconstruction:** `codesign/tick_e2e/g3_tick_bound_real_capture.json`, token position **127**, supplies **183 matrix calls** and **27,232 tile groups**. The reconstructed sequence contains **40 cached/wide changes**. Source `codesign/tick_e2e/g3_recipe.py:_runtime_pass` additionally places attention before each output projection: the primary SIM scenario charges **60 paged loads versus 20 generic reloads**, cancelling common attention traffic. The generator's branch-elision metadata yields **47,076 removed scalar instructions**, including **21,232 taken branches**. These are instruction counts, not measured cycle savings. The estimator records the exact schedule and all input hashes.

Loading on every command is a poor policy: **SIM**, even assuming **1 exposed cycle** per removed scalar instruction, it regresses by **0.556535 ms/token** with the Tick fit or **1.031605 ms/token** with the v4 apparatus. The implemented mode cache therefore retains a page across consecutive commands of the same family. A future trained-runtime adapter must invalidate that cache whenever another overlay replaces the window; the current benchmark has one SP owner.

## What changes from the earlier pager

**VENDOR/DOC — `abi.h`, `layout.json`, `pages.ld`, `rsp_kernel.S`:** the prior loader reserved **768 B** for descriptor validation and running reloads. This consumer uses a **512 B** resident reservation containing **248 B** of dispatch/DMA code, leaving one **3,584 B** replacement window beginning at IMEM offset **0x200**. The immutable descriptors retain their big-endian offset/length/entry/ABI fields. The CPU checks those fields before use. The large window keeps the complete matrix's row and K loops together; no code reload occurs inside a dot product or a matrix command.

The CPU chooses **halted reloads** at the existing command-completion boundary. It starts code DMA, computes the next command's real activation-group sums, writes those sums back, then waits only for any transfer still outstanding. Both ROMs perform identical sum preparation. Fixture generation, the CPU oracle, result comparison, and output-buffer guard preparation occur outside the timed call and are never credited as overlap. The RSP's production weight ping-pong remains intact.

**MEASURED-PHYS locators:** the earlier pager correctness/timing capture is `../rsp_imem_paging`'s `turn2/console` archive and `codesign/tick_e2e/imem_paging_console_20261111.json`; the v4 transfer probe is `codesign/tick_e2e/imem_dma_probe_console_20261111.json`, source commit `015d7421`, receipt commit `3cb7210e`, ROM prefix `4482c117`. They measure different intervals. The pager's DPC issue-to-entry samples are not CPU Count launch-to-halt samples. `estimate.py` records both apparatus choices and delegates the current fitted transfer model to `codesign/tick_e2e/imem_paging.py`.

These measurements favor avoiding unnecessary launches/polls when the CPU already owns a halted boundary. They do not establish RSP compute progress during IMEM DMA. No IMEM half-buffer prefetch or useful RSP-compute overlap is claimed. The frozen pre-console SIM estimate conservatively credited no CPU preparation overlap. The physical fixture captures now show zero residual DMA wait, while the production overlap and exposed adapter cost remain separate modeling questions. The older PI/DMEM competition cells do not calibrate this CPU-preparation schedule, and no mixed-apparatus contention penalty is silently applied.

## Real code size and deterministic build

All sizes below are **VENDOR/DOC — final `pages.elf`, `generated/manifest.json`, and disassembly**:

| Region | Linked payload | Alignment inside payload | Role |
| --- | ---: | ---: | --- |
| Resident | 248 B | Included in reservation | Dispatch, completion and shared SP DMA helpers |
| Generic | 2,392 B | 4 B | Single-image baseline, both cache modes |
| Cached | 2,328 B | 4 B | Complete command for at most 512 columns |
| Wide | 2,320 B | 4 B | Complete command above 512 columns |

The specialized payload totals **4,648 B**, including alignment. Its actual opcodes total **4,640 B**. Excluding alignment, timing instrumentation and signatures leaves **4,496 B of command/math instructions**, still beyond IMEM capacity. The generic image spans **2,904 B**, including the resident reservation. Both paged paths are executed in the test; all versions contain the same **415-word** unrolled arithmetic stream.

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
PYTHONDONTWRITEBYTECODE=1 make -C benchmarks/n64/rsp_g3_paging test
```

The installed N64 toolchain is selected through `N64_INST`; the default `BUILD_DIR` is `/Volumes/NVM/AI_Agent_Runtime/tmp/rsp-g3-paging-pro`. Outputs include `g3_generic.z64`, `g3_paged.z64`, CPU/RSP ELFs, map/disassembly, `pages.inc`, source-transform manifest, and the placer's generated binaries/header/manifest.

`gen/main.go` extracts the checked-in production Batch, validates the encoded loop/branch structure, emits identical unrolled math for all modes, folds only the specialized mode conditions, and recomputes the enclosing encoded branch. Tests compare the original and expanded dynamic arithmetic/load/store instruction streams, including the useful outer-branch store delay slot. Source SHA **e0df57c9** identifies this build. Changed source is recorded and must still satisfy every structural check; there is no handwritten second arithmetic implementation in the paged arm.

The existing standard-library Go placer validates section ownership, linked addresses, protected/executing intervals, size and source-file bounds, and absence of unresolved/retained relocations. Linker `NOCROSSREFS` rejects references between mutually exclusive page sections. The manifest assigns aligned RDRAM offsets and records each page's SHA-256. Repeated generation and packing of identical inputs produce identical bytes. These checks do not prove arbitrary encoded/computed control flow; the encoded production body has its separate generator tests and disassembly audit.

## Exactness, DMA ownership and timing scopes

**VENDOR/DOC — `main.c`, production `kernels/gemv_i4.c`, and `rsp_kernel.S`:** the shared fixture builder creates legacy-packed logical INT4 weights and a paired encoding of the same values. The unchanged checked CPU oracle computes each signed dot, multiplies by its positive Q15 scale, floors each K-group contribution before accumulating, and rejects overflow. Its output is encoded into the exact planar low/high-half bytes expected from the RSP.

**ARES — archived raw logs:** each ROM executes **1,024 calls**, covering **10 fixtures**, **615 cached-mode calls** and **409 wide-mode calls**. The paged trace contains **554 reloads**, including repeated changes and residency hits. Dataset ID is **077212bf**. Full production row/column geometries include **704×512, 512×704, 640×512, 512×640, 512×512 and 128×512**, plus boundary/adversarial cases. Data vary between rows and K groups; scale and activation extremes are included. Every output byte is checked, as are output redzones, DMEM outside production scratch, constants, page signatures and group counts. The host also compares every paired sample's fixture, dimensions, input CRC, expected CRC and output CRC.

The CPU writes back immutable code/data before SP reads. Code DMA starts only with RSP halted and `DMA_BUSY | DMA_FULL` clear. Completion precedes command DMEM upload and RSP start. The production command and resident return both drain output DMA. Output buffers receive writeback/invalidate before dispatch and invalidate after completion; complete aligned readback buffers and guards avoid neighboring dirty-line sharing. `main()` starts with `t64_crash_recovery_install()` and links shared crash recovery, AUX and status support.

| Counter | Scope |
| --- | --- |
| `compute_dpc` | Accumulated instrumented math-body intervals, including setup/retirement and any instruction stalls from in-flight data DMA; not an active-cycle counter |
| `kernel_dpc`, raw start/end | Entire resident-dispatched command, including data DMA, control and final completion fence |
| `prep_count` | CPU activation-group-sum calculation and writeback |
| `load_enqueue_count` | CPU code-DMA issue sequence on a miss |
| `load_wait_count` | Residual CPU wait after useful preparation; zero when DMA is already complete at the check |
| `load_observed_count` | Issue to observed readiness after preparation; an upper bound on completion time, not bare DMA latency |
| `wall_count` | Code issue if needed, sum preparation, residual wait, command upload, RSP execution and halt observation |

**VENDOR/DOC — counter contract:** DPC deltas are masked to **24 bits**. The startup `CLOCK` record reports counter progress and nominal **46,875,000 Count ticks/s / 62,500,000 RCP ticks/s**; these are not calibrated observations. `timing_valid` checks progression, nonzero kernel/math intervals and wrap ambiguity. A functionally correct run with invalid timing is not a performance result. Counters, comparisons and debug output remain separate; Ares verifies function and record consistency only.

## Versioned Count snapshots and offline physical analysis

Version **2** uses one local Count snapshot helper with explicit instruction spacing and a compiler memory barrier. Its unsigned endpoint arithmetic remains strict. The physical behavior of this mitigation is still a console question.

The archived version-1 paged binaries contain an immediate `mfc0`/`subu` consumer. Their redundant guest duration is exactly one Count tick short in **274 / 284 samples**, while all output and guard checks pass. The validator accepts this relation only for physical version-1 logs bound to the exact frozen ROM hashes. It preserves raw values, reports `legacy_load_one_tick_short_samples`, and adds `load_endpoint_count_sum`; every other ROM, Ares capture and version-2 capture remains strict. The precise silicon mechanism is unresolved. See the linked report and `turn4/validator-notes.md`.

`analyze/` is a deterministic Go stdlib tool for passing physical joint receipts. It verifies preserved raw-log hashes and the pinned trained architecture before reporting paired fixture deltas, hit/miss strata and the source-derived token schedule. The complete reproduction command is in the linked report. It rejects emulator timing and incomplete or out-of-domain inputs.

**SIM — console-based mapping:** the trained schedule has **183 Batch calls/token**, with **181 exact-shape fixture matches**. The conditional service estimate is **0.709485 / 0.630986 ms/token saved** only if all saved RSP service reaches the critical path and the assumed shared adapter/overlap transfers. It uses hit-only kernel deltas and per-mode miss taxes to avoid counting reload effects twice. At **50%** critical-path exposure, with incremental page tax exposed, it is **0.184856 / 0.141609 ms/token**. No trained-token wall speedup is measured by these fixtures. The report explains why the v4 transport fit is not promoted to a global default and why the next larger attention candidate does not clear the build threshold.

## Reproduce Ares and SIM

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp \
  go run benchmarks/n64/rsp_g3_paging/runner/main.go \
  --baseline /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-g3-paging-pro/g3_generic.z64 \
  --paged /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-g3-paging-pro/g3_paged.z64 \
  --out /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-g3-paging-pro/ares-new \
  --timeout 120s

PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/n64/rsp_g3_paging/estimate.py \
  --layout-manifest /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-g3-paging-pro/generated/manifest.json \
  --source-manifest /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-g3-paging-pro/pages.inc.manifest.json
```

Use a fresh output directory. The runner launches each ROM sequentially from a verified read-only copy, seeds private Ares settings without changing the user's file, bounds execution, and terminates only its own child. It rejects malformed, missing, reordered or inconsistent samples. `--baseline-log` and `--paged-log` validate existing captures without launching an emulator. Receipts keep raw samples, source/deployed identities and timing scopes; emulator ratios are not physical speedups.

The estimator's `--prepare-count-ticks` and `--extra-load-count-ticks` are explicit assumptions, not hidden measured constants. Its optional state-elision inputs describe a separate candidate-B upper bound. The primary attention-reload model assumes a shared resident adapter for both candidates; a complete trained-runtime integration, concurrent PI effects and new CPU dispatch costs are not measured here.

## Console confirmation for the version-2 counter pair

The exact Ares-tested source ROMs are archived under `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn4/`; full hashes are in the linked report. This pair changes the counter apparatus, not the GEMV math or page layout. The hardware lane can use its owned session:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 benchmarks/n64/rsp_g3_paging/run_console.py \
  --baseline /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn4/g3_generic_v2.z64 \
  --paged /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn4/g3_paged_v2.z64 \
  --out /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn4/console-v2 \
  --seconds 120 --wait-lock 0 --execute
```

Without `--execute`, this performs a dry run and imports no console modules. One bounded `sc64_session` owns both uploads/captures and verified park teardown. The adapter preserves source and workload-stamped deployment ROMs, verifies that only the declared header changed, and records separate hashes. Upload success is not reported as ROM readback verification.

Require joint numerical/guard success and matching dataset/checksum first. Then use per-fixture `wall_count` and `kernel_dpc`, alongside `compute_dpc`, page-hit/miss counts, `load_enqueue_count`, residual `load_wait_count` and `prep_count`, to decide whether specialization wins after its actual overhead. Inspect clock validity and repeat with reversed order if the physical difference is near noise. Do not turn the expected small GEMV delta into an unmeasured trained-token speedup. The implementation turn itself does not access the console or SC64.
