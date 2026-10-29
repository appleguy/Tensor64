# SCO-178 N6 report — cartridge/SD asset map and addressability

**Status:** IN REVIEW. **Evidence:** HOST source analysis, ANALYTIC plan arithmetic, and HOST SIM of an SD page-cache fixture using an existing PHYS service calibration. **Artifact state:** UNCLEAN; residuals are listed below. No clean fit, speed, or quality claim is made.

## Result

The pinned SC64 map exposes a fixed 64 MiB SDRAM ROM window at N64 PI `0x10000000`–`0x13FFFFFF`, mapped to internal SDRAM offsets `0x00000000`–`0x03FFFFFF`. The source map and `n64_pi.sv` contain no N64-visible SDRAM bank-select register. A 512 MiB SD backing size therefore cannot be described as 512 MiB of direct PI-addressable ROM. Bytes above the 64 MiB window need an explicit fill into a PI-addressable destination and a measured access schedule; otherwise the validator rejects them.

The current Lightning candidate remains unvalidated. The canonical tree has a draft architecture config and a generic tile quantization/parity utility. A read-only SCO-133 artifact lookup found a retained grouped-size exporter manifest, but no trained image, per-tensor offsets, enclosing-file layout, runtime asset ABI, or ELF/linker map. The validator therefore represents all seven runtime-read groups as unresolved and fails closed. The two generated images are sparse all-zero **aggregate extent** fixtures; they prove boundary behavior and flag absent candidate bytes. They do not establish a tensor-level same-layout synthetic export because the exporter did not define a loadable N64 section layout.

## Pinned source and corrections

The SC64 mirror is pinned to upstream commit `a1e7996d2cbece686820a5c785029c68514f17b0` (corpus checkout `8af6dbc02de9ab3c68e36ccf861eee05152daba6`). SHA-256:

- `docs/01_memory_map.md`: `f1520373c05a7becaf571aff059f0e668a75f9a3e4b8c8c58bac2d0fb8c12e9b`
- `fw/rtl/n64/n64_pi.sv`: `2a6dc471072392c20a53fa34039cad437ba233828320c75aeb9b821a208d615a`

The memory-map document lines 44–64 give a 64 MiB SDRAM ROM mapping at `0x10000000`, a separate 14 MiB extended Flash mapping at `0x14000000`, an 8 KiB BlockRAM mapping at `0x1FFE0000`, and write-enable conditions. In `n64_pi.sv` lines 151–156 define the overlay offsets and lines 183–247 decode DD, save, and normal ROM access; the normal ROM mapping subtracts `0x10000000` to form the fixed SDRAM offset and gates writes on `rom_write_enabled`. No software-selectable SDRAM bank appears in that N64-facing decode. This is source-derived behavior for the pinned upstream revision, not proof of an installed cart image.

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

UNCLEAN residuals: candidate code/tensor offsets and sizes; export byte order and section alignments; actual maximum runtime read and write lengths; asset lifetimes/aliasing; candidate SD lookup trace and CRCs; complete build/export digest; and deployed serialization for 36 learned tensors remain unresolved. The current candidate result remains `REJECT_OR_INDETERMINATE` by design.

**Next machine action:** if a complete candidate export/loader manifest is published in the exporter lane, run it through this validator and replace only the resolved fields. Until then, keep the current fail-closed disposition and do not infer a 512 MiB direct PI window from SD backing capacity. The dismissed human question is answered in the interaction history; this report does not repeat it or require a trained image to preserve the current result.


## Continuation update — automatic candidate evidence lookup

The user response said they did not know the candidate image location and that this should not be a human question. I treated that as direction to search the existing candidate lane, not as a source of missing technical values. The lookup found [SCO-133's report](/SCO/issues/SCO-133#document-report) and its attached evidence package (attachment `f9a68b1c-0996-4417-9bf9-8071e7c7fc4b`, SHA-256 `fa1818d124dc8eda725540c69ef0d4e180973b88fc4ddb735514b83e642cf6f1`). The ZIP contains `sco133/retained_exporter_manifest.json`; the member SHA-256 is `8aa1c650469f462c2f576e4ec30217dd8f6bed8fca72a7478dce50a7a10ca3a5`.

The retained manifest pins the draft config SHA-256 `e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92` and records the prior exporter SHA-256 `a1b2a89afa53dd91e096dd8afbd5c6a2a89e99f92d55660049b9dda6bb6e3347`. It says `exporter_rerun=false`; the result is a parity receipt, not a trained image. The SCO-133 ZIP has no packed model file or ELF/map. No trained image SHA-256 or workspace path is recorded in the accessible SCO-133 artifacts; its report states that no trained checkpoint/export was used.

| Retained exporter group | Tensors | Packer bytes | Placement |
|---|---:|---:|---|
| Token embedding | 1 | 4,227,072 | unresolved |
| Engram-v2 tables | 8 | 427,824,992 | unresolved |
| Engram-v2 projections | 2 | 264,192 | unresolved |
| Trunk, attention, shared FFN, and experts | 90 | 58,287,360 | unresolved |
| Rank-128 head | 2 | 1,089,792 | unresolved |
| **Packed total** | **103** | **491,693,408** | **not an image layout** |

This size inventory narrows the candidate question but does not give a runtime asset map. The 103 packed blobs alone are 424,584,544 bytes larger than the full 64 MiB direct SDRAM window. They are 45,177,504 bytes below the nominal 512 MiB SD backing capacity, before code, metadata, and the 36 learned tensors omitted from the exporter. These are ANALYTIC totals only: no offsets or loader are specified, SD bytes are not directly PI-addressable, and the omitted tensors' deployed sizes are unknown. The `alignment=1` entries apply to blobs returned by the host packer, not to an enclosing image or N64 runtime addresses.

The machine-readable follow-up inventory is [candidate_export_inventory_v1.json](/Volumes/NVM/Paperclip/workspaces/tensor64/novel_n6_asset_map/candidate_export_inventory_v1.json), SHA-256 `3e32ba220a4da4b8c50cb57889a6848d063d91bf68efb76c35a382b3ab5344ad`. The updated [media_map_v1.json](/Volumes/NVM/Paperclip/workspaces/tensor64/novel_n6_asset_map/media_map_v1.json) links that inventory while retaining null candidate offsets and seven unresolved runtime-read groups. No validator code changed in this continuation; the previously reported 14/14 synthetic checks and 16-mode enumeration remain the last validator run. The dismissed question was not reopened.

Continuation lookup and artifact checks were read-only except for the N6 files listed above:

- Paperclip `GET /api/companies/{companyId}/issues?q=SCO-133`, then `GET /api/issues/61a8bb38-9e54-44f2-9331-0e9e58873dee/documents` and `/attachments`.
- Downloaded the listed attachment and inspected its ZIP members without executing any included code; verified archive SHA-256 against the attachment record and hashed the retained manifest member.
- Parsed the retained manifest into `candidate_export_inventory_v1.json`; checked the group sums equal 103 tensors and 491,693,408 packed bytes.
- No exporter rerun or image-generation command was used.

## Manual N64 skills loaded for this run

Loaded in full from their on-disk `SKILL.md` paths: `n64-corpus-navigation`, `n64-platform-overview`, `n64-reference-research`, `n64-reference`, `n64-corpus-retrieval`, `tensor64-codesign`, `tensor64-assets`, `z-agent-tensor64-hil`, `n64-pi-dma-analysis`, `n64-cartridge-streaming-engram`, `n64-summercart64`, `n64-physical-measurement`, `n64-benchmark-rom`, `n64-rom-layout-and-assets`, and `n64-flashcart-usb-debugging`. All paths were readable. The `z-agent-tensor64-hil` console reference was loaded because the deliverable includes a nonexecuted Lead CRC replay recipe; it supplied guidance only and no console authority.

Skipped on purpose: `n64-libdragon-development` (no application build or SDK change), `n64-cache-and-dma-coherency` (no candidate DMA implementation or cache-buffer contract is available), `tensor64-sc64-loop` (no console session), and `n64-flashcart-implementation-analysis` (no cross-cart comparison). Other subsystem rows for RDRAM/RI hardware, Expansion Pak design, RSP/RDP, CPU, Joybus, and ROM byte-order conversion do not affect this host-side address map.

## Plain-language Tensor64 Wiki note

SummerCart64 exposes 64 MiB of cartridge SDRAM through the N64's Parallel Interface. A 512 MiB SD card is storage space; the N64 cannot read all of it directly through PI without an explicit fill into a mapped destination. SCO-133 supplies packer size totals for 103 candidate tensors, but no trained image, runtime address map, or loader format. The N6 validator therefore keeps candidate placement and SD paging unqualified. Evidence pointers: this report; `media_map_v1.json`; `candidate_export_inventory_v1.json`; `validate_asset_map.py`; and the pinned SC64 sources `n64-reference/flashcarts/sc64/source/docs/01_memory_map.md` and `fw/rtl/n64/n64_pi.sv` at upstream revision `a1e7996d2cbece686820a5c785029c68514f17b0`.
