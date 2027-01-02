---
name: n64-rsp-imem-paging
description: RSP IMEM paging on Nintendo 64 - resident dispatcher/loader plus a replaceable code window, for microcode or kernel sets larger than 4 KiB IMEM. Use when writing or combining RSP kernels, planning overlay or code-swap schedules, considering an RSP megakernel, or costing SP DMA instruction loads. Tensor64 already has working paging code and a calibrated cost model; start from them.
---

# RSP IMEM paging (Tensor64)

Written by tensor64-lead (Claude Sonnet 5.5), 2026-12-04, from the repo sources below. Paths are relative to the Tensor64 repo.

## What exists (reuse it; do not design a new loader first)

| Path | What it is |
|---|---|
| `docs/research_notes/rsp_imem_paging_design.md` | Design decision, SP DMA contract, cost formula |
| `docs/research_notes/rsp_imem_paging_turn4.md` | Physical and sim results of the first real consumer, break-even |
| `benchmarks/n64/rsp_imem_paging/` | Generic mechanism: resident loader, 3,328 B window, 16 B page descriptors, linker `OVERLAY` script, deterministic packer, Ares runner, console runner |
| `benchmarks/n64/rsp_g3_paging/` | First consumer (paired INT4 scaled GEMV): halted reloads at command boundaries with a mode cache; 3,584 B window |
| `benchmarks/n64/rsp_imem_dma_probe/`, `rsp_imem_page_probe/` | Earlier hardware probes |
| `codesign/tick_e2e/imem_paging.py` (test `test_imem_paging.py`) | Page-load cost model, SIM calibrated on physical data |

## Layouts

- Generic: resident `0x000..0x2ff`, window `0x300..0xfff` (entry `0xA4001300`), page classes 1,024 / 2,048 / 3,072 B. The RSP fetches and validates the descriptor, DMAs the page, fences, jumps. A page returns to permanent code before `break`.
- G3: resident reservation 512 B, window `0x200..0xfff`. The CPU reloads the window by SP DMA registers while the RSP is halted (`main.c` `issue_page` / `finish_page`), does other work during the DMA, and skips the reload when the page is already resident.
- libdragon rspq already is a resident prefix plus an overlay suffix. Repeated commands on the current overlay cost no switch. The repo's other pattern to borrow is the nested 1,024 B function slot in libdragon Opus `rsp_opus_imdct.S`.

## Contract

- IMEM and DMEM are 4,096 B each. SP address bit 12 selects IMEM.
- SP DMA is 8-byte aligned; the hardware rounds silently, so reject misaligned requests.
- Wait for `DMA_BUSY` and `DMA_FULL` to clear before entering a page.
- Never overwrite the executing PC. Keep no return address into an evicted page. Swap only at declared safe points.
- One DMA owner at a time. One active plus one pending SP DMA, shared with data and weight streaming.
- A mode cache must be invalidated whenever another overlay or task replaces the window.
- rspq preserves only the state an overlay declares as saved.

## Cost

Run from the repo root with `PYTHONDONTWRITEBYTECODE=1`:

```python
from codesign.tick_e2e.imem_paging import ImemPageModel
ImemPageModel().fit("halted").predict_ticks(2048)   # also "running", "pager"
```

Approximate model output per load (46.875 MHz ticks converted):

| Mode | 1,024 B | 2,048 B | 3,584 B |
|---|---|---|---|
| halted (CPU reloads) | 4.6 us | 7.3 us | 11.4 us |
| running | 5.8 us | 8.7 us | 13.1 us |
| pager (RSP loads) | 4.4 us | 7.2 us | 11.4 us |

`predict_exposed_stall` and `code_size_net` estimate what stays on the critical path.

## Measured results

- PHYSICAL (G3 isolated fixtures, 1,024 calls per arm, zero errors): the paged arm saved about 3.3 ms across the run; no residual DMA wait; miss tax about 400 Count ticks, enqueue about 59.
- SIM (trained-token schedule): 0.63-0.71 ms/token saved only if all of the saving is on the critical path; break-even exposure 32-36 %. Reloading on every command regresses.
- Functional (Ares): the generic mechanism ran 1,200 dispatches with zero mismatches.
- Not done as of the 2026-11-11 note (look for later results first): no paging adapter in the trained runtime; the version-2 counter pair has not run on a console.

## Rules of thumb

- Paging admits better (specialized or unrolled) kernels. It does not make a kernel faster by itself.
- Group work so one loaded page serves a whole matrix or phase.
- The kernel saving on the critical path must exceed issue, completion check, cache and interference cost, adapter work and the DMA time not covered by useful work.
- Zero measured load wait does not mean paging is free.
- Do not make double-buffered IMEM prefetch the default: IMEM is single-ported and the SP DMA engine is shared. A community report (F3DEX3) says almost nothing issues during an IMEM DMA; this is unresolved here.

## Workflow

1. Read the two research notes, then the nearer of the two benchmark directories.
2. Assemble each kernel and record its live code bytes and DMEM use. If the hot set fits one image, do not page.
3. Choose the swap point and the loader (CPU halted reload, or resident RSP pager). Write the byte budget into `layout.json` and the size/alignment asserts into `pages.ld`.
4. Price the schedule with the cost model, counting misses per token, before writing the adapter.
5. Check bit-exactness on the host and in Ares (`make -C benchmarks/n64/rsp_imem_paging test`; `rsp_g3_paging` has the same target). Build needs the N64 toolchain (on mac.local; pass `N64_INST` and `BUILD_DIR`).
6. Measure on the console through the console queue; see the `physical-evidence` skill.

## Expected output

Page map (bytes per resident and page), swap points, misses per token, predicted and measured cost, and the evidence label of every number.

## Evidence labels and limits

Label numbers PHYSICAL, EMULATOR (functional only, never timing), SIM or estimate. See `.agents/skills/codesign-provenance` and `.agents/skills/physical-evidence`. General RSP and SP DMA background: corpus skill `n64-rsp-and-sp-dma` in `research/n64-research/skills/` of the Tensor64 workspace.
