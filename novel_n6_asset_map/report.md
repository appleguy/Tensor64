# SCO-178 N6 report — cartridge/SD asset map and addressability

**Status:** IN REVIEW. **Evidence:** HOST source analysis, ANALYTIC plan arithmetic, and HOST SIM of an SD page-cache fixture using an existing PHYS service calibration. **Artifact state:** UNCLEAN; residuals are listed below. No clean fit, speed, or quality claim is made.

## Result

The pinned SC64 map exposes a fixed 64 MiB SDRAM ROM window at N64 PI `0x10000000`–`0x13FFFFFF`, mapped to internal SDRAM offsets `0x00000000`–`0x03FFFFFF`. The source map and `n64_pi.sv` contain no N64-visible SDRAM bank-select register. A 512 MiB SD backing size therefore cannot be described as 512 MiB of direct PI-addressable ROM. Bytes above the 64 MiB window need an explicit fill into a PI-addressable destination and a measured access schedule; otherwise the validator rejects them.

The current Lightning candidate remains unvalidated. The canonical tree has a draft architecture config and a generic tile quantization/parity utility, but no candidate-pinned export section manifest, trained image, or ELF/linker map. The validator represents all seven runtime-read groups as unresolved and fails closed. The two generated images are sparse all-zero **aggregate extent** fixtures; they prove boundary behavior and flag the absent candidate bytes. They do not establish a tensor-level same-layout synthetic export because the export section map is missing.

## Pinned source and corrections

The SC64 mirror is pinned to upstream commit `a1e7996d2cbece686820a5c785029c68514f17b0` (corpus checkout `8af6dbc02de9ab3c68e36ccf861eee05152daba6`). SHA-256:

- `docs/01_memory_map.md`: `f1520373c05a7becaf571aff059f0e668a75f9a3e4b8c8c58bac2d0fb8c12e9b`
- `fw/rtl/n64/n64_pi.sv`: `2a6dc471072392c20a53fa34039cad437ba233828320c75aeb9b821a208d615a`

The memory-map document gives a 64 MiB SDRAM ROM mapping at `0x10000000`, a separate 14 MiB extended Flash mapping at `0x14000000`, and a separate 8 KiB BlockRAM mapping at `0x1FFE0000`. In `n64_pi.sv`, the ROM decode selects the SDRAM path from the PI address and computes the internal offset; no software-selectable ROM bank appears in that path. `ROM_WRITE_ENABLE` can enable writes to the normal ROM mapping, so runtime writes must also be listed when that configuration is used.

The mapped overlays and lifetimes are now explicit:

- Save emulation uses SDRAM `[0x03FE0000,0x04000000)` (128 KiB) only when an SRAM/FlashRAM save type is selected. The same range is used for the cited SRAM telemetry.
- DD IPL/FULL mode remaps `[0x03BC0000,0x03FC0000)` (4 MiB) as read-only DD IPL data. With DD disabled, those offsets remain normal ROM space; with DD enabled, candidate assets there are rejected.
- libdragon’s SC64 debug path starts at ROM offset `0x03800000`. Its header configures an 8 MiB USB I/O area; `usb_sc64_write` transfers in 512-byte PI DMA chunks and advances the destination. The function does not itself clamp the payload to the configured window. The map conservatively reserves the full configured 8 MiB while debug output is enabled and records that a real deployment must prove its payload limit. This is stricter than the existing `x5v6_moe.py` 1 MiB reserve and avoids relying on an unverified shorter maximum.
- The proposed page cache reserves all 8 KiB of BlockRAM as sixteen 512-byte sectors. It is a model for explicit paging only, not an existing candidate firmware implementation.

One SCO-133 interpretation is corrected here from source. The candidate draft has `use_engram=false` and a non-null `engram_v2`. In `experiments/t64_quality/t64cs_hybrid.py` (SHA-256 `032408a4bd8c3080d944a03b0bab28977e138af982e093495ea5bdf3631d58d8`), lines 408–411 construct `EngramV2` for non-null `engram_v2` and assert `use_engram` is false because it disables the legacy Engram implementation. Thus the false flag does not establish that Engram-v2 is absent. The config remains a draft and still does not establish deployed tensor bytes or offsets.

## Bytes by medium and policy comparison

The plan §6c has two distinct cartridge totals; both stay labeled ANALYTIC rather than being silently reconciled:

| Medium or scenario | Bytes | Addressability / result |
|---|---:|---|
| SC64 SDRAM, scenario-table payload | 64,246,272 | Below raw 64 MiB capacity by 2,862,592 B; with save mapped, aggregate capacity margin is 2,731,520 B. This is not a section-map or fit proof. |
| SC64 SDRAM, 16K row-packed replacement image | 67,948,672 | Exceeds all 64 MiB SDRAM by 839,808 B and exceeds the save-aware 66,977,792 B envelope by 970,880 B. Direct flat mapping is rejected. |
| SD table, raw layout | 427,824,992 | Backing only; not directly PI-addressable. |
| SD, sector-bounded packed layout | 429,504,512 | Backing only; not directly PI-addressable. |
| SD, sector-bounded plus prefix | 433,698,816 | Fits the 512 MiB (536,870,912 B) backing cap by 103,172,096 B; still requires explicit paging and service validation. |
| SC64 BlockRAM page-cache reservation | 8,192 | Sixteen sectors; reserved only in the proposed paging mode. |

The plan’s 64,246,272 B table scenario fails the aggregate capacity screen when DD is mapped (4 MiB exclusion plus save leaves 62,783,488 B, a 1,462,784 B deficit). When debug is enabled, the conservative 8 MiB debug window leaves 56 MiB (58,720,256 B), a 5,526,016 B deficit. The 67,948,672 B replacement image fails even with no overlays. These are necessary capacity checks only: actual section offsets, padding, read/write lifetimes, and PI traffic are absent.

The plan also reports 14,795,024 PI weight bytes/output for the streamed-head case and 13,705,232 for resident-head. Those remain traffic estimates, not speed conclusions. SD layout arithmetic confirms that a naïve 34-byte row crosses a 512-byte boundary for 16 of each 256 row starts (6.25%); the plan’s sector-bounded layout is an alternative, not an exported candidate.

For paging, the host simulator uses the existing random 512-byte SD p99 of 839 μs. Its explicit comparator is a 1,000 ms/output ceiling (1 tok/s) minus the existing A2 P3p 936.794 ms p5-steady reference, leaving 63.206 ms for serialized SD service. An eight-sector miss pattern costs 6.712 ms at that p99 model. A deterministic four-output LRU trace reserves 8 KiB, performs 32 fills for 24 unique sectors, incurs 4,096 duplicated transfer bytes after eviction, and records 16 evictions. A 76-miss output costs 63.764 ms and is rejected against the 63.206 ms allowance. This is a synthetic trace, not the candidate’s access pattern; the candidate paging policy remains unqualified. Existing physical notes also report 6.53–7.58 ms added for smaller SD schedules and a full-layer BRAM case rising from 951.07 to 1,658.66 ms/token, so no overlap is credited here.

## Validator and fixtures

`validate_asset_map.py` checks half-open intervals, source-media bounds, alignment, maximum read lengths, byte-order fields, repeated asset overlap, live write/read and write/write collisions, conditional DD/save/debug mappings, SD-vs-PI access, and unsupported bank assumptions. It enumerates all 16 combinations of USB debug, save emulation, DD mode, and paging. It rejects any direct read crossing 64 MiB or any requested nonzero bank.

The HOST synthetic suite passes 14/14 checks: valid low ROM read; USB/debug collision; save collision; debug/save writer collision; debug/DD mapping collision; DD-disabled ROM pass; DD-enabled redirect rejection; 64 MiB boundary crossing; unsupported bank rejection; overlapping asset rejection; SD-not-PI-addressable rejection; cache fills/duplicates/evictions; service-deadline rejection; and all-mode enumeration.

Sparse zero-fill aggregate files were created at the plan’s two candidate extents. The 64,246,272 B extent passes only the raw direct-window boundary check; the 67,948,672 B extent is rejected as unbacked beyond the 64 MiB window. Both record zero trained bytes and the full extent as absent candidate bytes. They are not actual ROMs or trained exports.

## Commands and saved outputs

From the workspace root:

```text
python3 novel_n6_asset_map/validate_asset_map.py --mode self-test --out novel_n6_asset_map/self_test_results_v1.json                  exit 0; 14 passed, 0 failed
python3 novel_n6_asset_map/validate_asset_map.py --mode all-modes --out novel_n6_asset_map/mode_matrix_v1.json                    exit 0; 16 modes enumerated
python3 novel_n6_asset_map/validate_asset_map.py --mode capacity --make-sparse-fixtures --out novel_n6_asset_map/capacity_comparison_v1.json  exit 0; extent fixtures checked
python3 novel_n6_asset_map/validate_asset_map.py --mode cache --out novel_n6_asset_map/page_cache_comparison_v1.json               exit 0; synthetic LRU and deadline cases saved
python3 novel_n6_asset_map/validate_asset_map.py --mode candidate --out novel_n6_asset_map/candidate_validation_v1.json           exit 3; expected fail-closed result, 7 unresolved runtime-read groups
```

Python AST parsing and all 7 JSON document parses passed. The first overlap-fixture attempt used adjacent, non-overlapping half-open ranges; that fixture was corrected to a genuine overlap and the final 14-check run passed.

Core artifact commit: `d51a491cdf5f0c8d045b6315a7728e2c731a63ba`. The source tree and physical evidence were read-only; only `novel_n6_asset_map/` was written. No console, SC64 lock, device or firmware upload, GPU, training, scoring, firmware, voltage, or power-cycle action occurred. The ZIP package is for Paperclip evidence delivery only.

## What this does not show

This HOST work does not show an exact trained candidate export, a per-tensor same-layout image, candidate linker/ELF fit, actual SD page request counts, candidate PI bytes or throughput, model correctness/quality, physical behavior on a particular SC64 board, or clean-data status. The service values are pre-existing PHYS calibration inputs; no new PHYS measurement was made. No lockbox role was trained on or scored.

## Residuals and exact next step

UNCLEAN residuals: candidate code/tensor offsets and sizes; export byte order and section alignments; actual maximum runtime read and write lengths; asset lifetimes/aliasing; candidate SD lookup trace and CRCs; and candidate build/export digest are unresolved. The current candidate report remains `REJECT_OR_INDETERMINATE` by design.

**Next step:** the Mac Inference Lead supplies a candidate-pinned export manifest and image digest containing every runtime-read asset’s medium, offset, raw length, byte order, alignment, max read, and lifetime, plus every runtime-written telemetry/save/debug/page-cache interval and max write. Then replace the aggregate-only fixtures with a shape-faithful synthetic export, rerun all 16 modes and the page-service trace against the actual request sequence, and attach the deterministic CRC read list. Until that input exists, retain the current fail-closed disposition.
