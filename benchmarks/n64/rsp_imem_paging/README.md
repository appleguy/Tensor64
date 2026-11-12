# RSP IMEM paging ROM and deterministic layout tool

Runnable implementation for Beads b-rx1p.3, following the accepted [paging design](../../../docs/research_notes/rsp_imem_paging_design.md). The resident dispatcher loads mutually exclusive pages from RDRAM into a fixed IMEM window. The CPU checks real DMEM results after every dispatch. This is a correctness and load-cost probe; the page padding is deliberate transfer-size stress, not an optimized neural kernel.

**ARES — functional evidence:** the saved run completes **1,200 dispatches** with **zero numerical/descriptor/timestamp mismatches, zero guard errors, and six successful invalid-request checks**. Page completion counts are **393 / 420 / 387**, and the final checksum is **2196769955**. Locators: `main.c`, `runner/main.go`, and `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn2/ares/receipt.json` with its sibling `raw.log`. No MEASURED-PHYS result is claimed here. Emulator counter values are not console timing evidence.

## Build and focused tests

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
make -C benchmarks/n64/rsp_imem_paging test
```

The default `BUILD_DIR` is `/Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro`; override it for an independent build. The installed N64 toolchain is selected by `N64_INST`. Go uses only the standard library, without a module download. The build produces `rsp_imem_paging.z64`, the CPU ELF, `pages.elf`, map/disassembly, and `generated/` artifacts outside the checkout.

`make test` builds the ROM, runs the packer and capture-validator tests, and verifies expected linker failures for a page-to-page relocation and resident overflow. Packer tests cover malformed ELF/plan inputs, executable/protected interval collisions, oversize and truncated sections, retained relocations, entry ownership, and deterministic output. Validator tests cover guest failures, missing/duplicate/out-of-order records, inconsistent counters and checksums, premature exit, timeout, and unusable clock samples. Unusable timing can still produce a valid functional result.

`main()` starts with `t64_crash_recovery_install()`. The ROM links `crash_recovery.o`, `sc64aux.o`, and the shared status implementation. Recovery and session integration reuse the repository implementations.

## Placement and descriptor ABI

All quantities in this section are **VENDOR/DOC — source/build facts**, located in `abi.h`, `layout.json`, `pages.ld`, `rsp_pages.S`, and the generated `manifest.json`.

| Region | IMEM byte range | Payload / reservation |
| --- | --- | --- |
| Resident dispatcher and return | `0x000..0x2ff` | 408 B code; 768 B reserved |
| Shared replacement window | `0x300..0xfff` | 3,328 B capacity; entry at `0xA4001300` |
| Page A | Same replacement window | 1,024 B; blob offset 0 |
| Page B | Same replacement window | 2,048 B; blob offset 1,024 |
| Page C | Same replacement window | 3,072 B; blob offset 3,072 |

The page blob totals **6,144 B**; resident plus page payloads total **6,552 B**, exceeding the **4,096 B** IMEM capacity. Only the selected page is resident. Each page includes a real **64-word** scalar transform and explicit padding. Page IDs must equal table index plus one for this probe; every entry must be the start of the replacement window.

Each immutable, big-endian **16 B** descriptor contains:

| Offset | Field | Meaning |
| --- | --- | --- |
| `+0` | u32 blob offset | Relative to the CPU-supplied physical RDRAM blob base |
| `+4` | u16 SP address | `0x1300`: IMEM selection plus window offset |
| `+6` | u16 length minus one | Padded SP DMA length encoding |
| `+8` | u16 entry PC | `0x300` |
| `+10` | u16 ABI | `1` |
| `+12` | u32 page ID | `1`, `2`, or `3` |

The CPU writes back the resident image, immutable table, blob and command buffers before DMA. Once started, the RSP owns SP DMA through halt. Permanent code drains `DMA_BUSY | DMA_FULL`, fetches the descriptor into DMEM, validates it, issues the code DMA, fences completion, and jumps into the page. Every page returns to permanent code before `break`. The next dispatch restarts the resident entry; the CPU does not reload the resident image per dispatch.

Runtime checks reject an invalid index, unaligned table/blob/source, unexpected ABI/ID/entry/destination, invalid DMA length, window overflow, blob overflow and physical RDRAM overflow. The invalid-request suite explicitly exercises an attempted destination in executing resident code. Source and destination bounds are checked before issuing the code DMA; DMEM data and IMEM code transfers are serialized on the SP engine.

The page transforms use defined modulo-32-bit arithmetic: A performs an affine transform with the word index; B rotates a key-XOR value and adds the previous input; C computes a prefix sum and XORs an indexed key. Independent CPU expressions check every output word. The harness also checks the fetched descriptor, page signature, raw timestamp delta, and every byte outside the allowed DMEM output/descriptor/statistics regions. Mixed deterministic page order, fresh edge-case/random inputs, and a chained checksum expose stale-page and stale-data errors.

## Deterministic placer

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/rsp_imem_paging
GO111MODULE=off go run ./pack \
  -elf /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/pages.elf \
  -plan layout.json \
  -out /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/generated
```

`pages.ld` gives each page the same link address using `OVERLAY ... NOCROSSREFS`. The placer accepts the final big-endian MIPS ELF, checks its linked addresses against the plan, and assigns distinct RDRAM blob offsets in manifest order. It does not relocate already linked machine code. Resident symbols are legal return targets; references between mutually exclusive page sections fail the link.

Outputs are `resident.bin`, `pages.bin`, `descriptors.bin`, `generated.h`, and `manifest.json`. The header contains aligned `static const` arrays for the resident, blob, and descriptor table. The manifest records source ELF, resident, blob, table, and individual page SHA-256 values, addresses, padded lengths, entries, and protection declarations. **VENDOR/DOC — `pack/main.go`:** blob entries are aligned to **16 B**; exact DMA sizes remain multiples of **8 B**, with deterministic zero-filled gaps where necessary.

The same ELF bytes and plan produce identical output bytes, independent of input/output directory names. Both synthetic tests and a second packing of the actual linked ELF compare every output. This guarantee does not claim compiler reproducibility across toolchains or source paths.

The tool rejects replacement-window overlap with resident, protected, or declared executing ranges; overlapping ELF file payloads; size/IMEM overflow; undeclared allocated sections; undefined symbols; retained relocations; and entries outside their owning executable section. Multiple pages intentionally share the replacement window and are never simultaneously resident. The manifest declarations and `NOCROSSREFS` do not prove arbitrary numeric/encoded/computed jumps, return lifetimes, DMA ownership, or runtime physical addresses. The assembly remains part of the audited contract. The general packer permits layouts more flexible than this probe's fixed entry and sequential page-ID ABI; keep those runtime constraints when changing `layout.json`.

## Timing contract

**VENDOR/DOC — `rsp_pages.S`, `main.c`:** permanent code reads the **24-bit** `DPC_CLOCK` immediately before writing the code DMA length register. The first instruction of every page reads the same counter. `load_dpc = (entry_dpc - issue_dpc) & 0x00ffffff` therefore covers issue, DMA, completion polling, branch/entry overhead and the timestamp reads. It excludes the preceding descriptor DMA and CPU command upload. It is not a bare DMA-engine latency measurement.

`wall_count` brackets CPU `rsp_run_async()` through `rsp_wait()`: it includes descriptor fetch, validation, load, page computation and halt observation. CPU input upload and output readback lie outside that bracket. Debug output and AUX progress calls also lie outside it.

The startup `CLOCK` record checks whether DPC progresses against CPU Count and records DP status. `timing_valid` screens for a stopped/zero counter or a possible wrap ambiguity using the CPU wall interval. **VENDOR/DOC — `main.c`:** the nominal frequencies recorded are **46,875,000 Count ticks/s** and **62,500,000 RCP ticks/s**; the wrap screen uses their nominal ratio. These are not measured calibration. A nonzero DPC delta and `timing_valid=1` alone do not establish physical clock accuracy or continuous counter operation. Preserve raw counters; b-rx1p.2 must confirm their interpretation on the console before fitting cost.

This ROM supplies a running-resident, idle-data baseline at its page payload sizes. The full transfer sweep, halted-versus-running comparison, and simultaneous PI/DMEM cases remain the parallel b-rx1p.2 measurement work. It does not claim transfer/compute overlap or a throughput gain.

## Ares execution and capture validation

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp \
  go run benchmarks/n64/rsp_imem_paging/runner/main.go \
  --rom /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/rsp_imem_paging.z64 \
  --out /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/ares-new \
  --timeout 90s
```

Use a fresh output directory. The runner pins a read-only ROM copy, hashes it, launches only its own Ares child, and terminates only that child after completion or failure. It copies the installed Ares settings into the private run directory before applying overrides; the user's settings file is not modified. `--settings-template` can select another complete template. The receipt records ROM, log, executable and template hashes and the exact command. `--log capture.log` validates an existing capture without launching Ares.

The validator requires all expected samples, every page, zero guest mismatch/guard counts, matching signatures, consistent raw timestamp deltas, consistent timing-validity totals, the ordered invalid-request results, and a successful final checksum/count record. It rejects partial logs. Numerical truth comes from the ROM's CPU reference; the host validates the reported oracle and capture consistency rather than reconstructing unlogged inputs.

## Console request for the hardware lane

The verified source ROM and Ares artifacts are preserved under `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn2/`. No console or SC64 was accessed during this implementation.

For an authorized hardware slot, run from the checkout:

```sh
python3 benchmarks/n64/rsp_imem_paging/run_console.py \
  --rom /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn2/rsp_imem_paging.z64 \
  --out /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn2/console \
  --seconds 90 --wait-lock 0 --execute
```

Without `--execute`, this only prints the plan and accesses no console modules. The adapter uses one bounded `sc64_session`, the acquired device's port, the shared checkout/status/ownership guards, and fail-closed verified park teardown. It preserves source and standard workload-stamped deployment ROMs separately, checks that stamping changes only the declared workload-header region, and records both hashes. Upload success is explicitly not ROM readback verification. The console raw log is validated against the deployed hash.

Deciding counters are `DONE.ok`, dispatch/page counts, numerical and guard errors, every `REJECT.errors`, and checksum consistency for function; then `CLOCK`, `issue_dpc`, `entry_dpc`, `load_dpc`, `wall_count`, and `timing_invalid` for cost. Treat a functional pass with unusable timing as a timing failure, not a speed result. Review per-size load distributions and wall intervals after clock calibration. Physical captures remain marked `MEASURED-PHYS; UNREVIEWED` until that review; Ares timing is never substituted for it.
