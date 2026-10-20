# Probe ROM 1a build receipt v2

**Task:** `20261019-164056-ca61` · **Lane:** H — Hardware & Execution

**Status:** signed INT2 predictions were frozen in a separate commit before the
ROM build. Native build and host checks passed. Physical HIL remains with the
authorized operator.

## Scope and numerical contract

ROM 1a covers six formats/contracts at 32×64 and 512×512: promoted grouped
INT4 control, signed row-scale INT4, signed two's-complement INT2, and grouped
INT4 batch-k at k=2, 4, and 8. INT2 weights are in [-2, 1], packed four per
byte with the lowest column in the least-significant bits. One Q15 scale of
512 applies per 8-row by 64-column tile. All formats use the same seeded int16
activation columns, an int64 host oracle, mathematical floor division, CRC32
outputs, guards, and canary checks. Predictions, sample order, and tick
conversions are frozen in
[`manifest.json`](../../benchmarks/n64/probe_rom1a/manifest.json).

## Frozen predictions

These are plan-derived engineering predictions from
`2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` §§3, 5, not measurements or
posterior confidence intervals. Tick estimates use 46.875 MHz CP0 Count and
exclude DMA, queue, command-boundary, and CPU epilogue overhead. Each cell is
`median [80% range]`.

| Case | Rate, MMAC/s | 32×64 full / resident ticks | 512×512 full / resident ticks |
|---|---:|---:|---:|
| Grouped INT4 control | 121 [108–134] | 793 [716–889] / 198 [179–222] | 101,554 [91,701–113,778] / 198 [179–222] |
| Signed row-scale INT4 | 150 [115–185] | 640 [519–835] / 160 [130–209] | 81,920 [66,422–106,852] / 160 [130–209] |
| Signed INT2 | 145 [80–230] | 662 [417–1,200] / 166 [104–300] | 84,745 [53,426–153,600] / 166 [104–300] |
| Grouped INT4 batch-k=2 | 160 [125–205] | 1,200 [937–1,536] / 300 [234–384] | 153,600 [119,883–196,608] / 300 [234–384] |
| Grouped INT4 batch-k=4 | 205 [150–270] | 1,873 [1,422–2,560] / 468 [356–640] | 239,766 [182,044–327,680] / 468 [356–640] |
| Grouped INT4 batch-k=8 | 245 [165–330] | 3,135 [2,327–4,655] / 784 [582–1,164] | 401,241 [297,891–595,782] / 784 [582–1,164] |

## Build and artifacts

The read-only native libdragon toolchain was accessed through
`/Users/tech/.local/share/n64-toolchain`. The build command was:

```sh
N64_INST=/Users/tech/.local/share/n64-toolchain \
  make -C benchmarks/n64/probe_rom1a \
  BUILD_DIR=/Volumes/NVM/AI_Coding_Projects/Tensor64_probe_rom1a_20261019_ca61_obj \
  ROM_BUILD_ID=probe_rom1a_v2_ca61 clean all
```

The Makefile sets SRAM 256 kbit and writes the established `NZL` marker at ROM
header offset `0x3b`, required by the SRAM capture preflight. The final ROM is
229,376 bytes, SHA256
`fcf5111b85e24faa44d61c5043f8919609478282be81ef4a3e4bf767e35e8716`, at
`/Volumes/NVM/Tensor64_work/probe_rom1a_20261019_ca61/probe_rom1a.z64`. The ELF
is 796,156 bytes, SHA256
`3c3eb32d18ba7297699480537b004a1dfc3d72a44225433d879bf021abb700de`, alongside
it. Both digests and build identity are recorded in that directory's
`manifest.json`; the HIL runner's `validate_build` preflight passed with the
NZL header and embedded ROM build ID. Build output and temporary objects stay
on NVM; no toolchain files were written.

The host contract and verifier suite passed:

```sh
/opt/anaconda3/bin/python3 -m pytest -q benchmarks/n64/probe_rom1a/test_probe_rom1a.py
# 4 passed
```

This includes compilation/execution of the shared C int64 oracle and INT2
decoder plus positive and rejection tests for synthetic telemetry. Verifier
usage on a future extracted capture is:

```sh
python3 benchmarks/n64/probe_rom1a/verify_probe_rom1a.py \
  /path/to/telemetry.txt \
  --manifest benchmarks/n64/probe_rom1a/manifest.json
```

An Ares functional smoke was attempted with NVM-only home/save paths. Earlier
attempts reported loading the ROM; a final 180-second attempt did not emit a
verified terminal status or save SRAM and was terminated. Its log is at
`/Volumes/NVM/Tensor64_work/probe_rom1a_20261019_ca61/ares-v2/ares.log`.
Therefore Ares functionality is unverified, and no emulator timing is claimed.

## Physical HIL handoff

No N64, SummerCart64, USB, or serial operation was performed. The exact HIL
command for the authorized operator is:

```sh
python3 scripts/run_probe_rom1a_physical.py \
  --build /Volumes/NVM/Tensor64_work/probe_rom1a_20261019_ca61 \
  --output /Volumes/NVM/Tensor64-Private/probe-rom1a/probe_rom1a_v2_ca61 \
  --wait-lock 300 --session-limit 1200
```

The runner validates ROM/ELF hashes, build identity, and SRAM marker before
acquiring `sc64_session`; it holds the shared SC64 lock across upload, passive
guest completion, SRAM capture, and strict verification, then issues the
guaranteed AUX reboot. The ROM records 12 cases × five measured samples after
one warmup per case. Only the future identified physical capture can establish
console timing or correctness.

## v2c: RSP DMEM audit and case markers

**Source commit:** `4bb7efa8b94ae96afcc5be948b63b4f2c0717cdb` (includes the
Probe ROM 1a instrumentation and bounds-check change in `8b29435`). The frozen
`manifest.json` predictions were not changed.

### Cause and fix

The v2b physical crash dump reports corrupted RSPQ state, but a source and built
RSP ELF audit did **not** find a DMEM buffer overrun. In the probe ELF, libdragon
reserves DMEM `[0x000,0x200)`, the overlay data is `[0x200,0xC90)`, and the saved
state is `[0x220,0xC40)`. Across all 12 frozen cases, the largest activation,
packed-weight, and output DMAs are 1,024, 256, and 264 bytes. The decoded-weight
vector stores cover 1,024 bytes; output vector stores cover at most 256 bytes,
followed by an 8-byte status range. Each range fits its ELF-symbol-defined
buffer. The scaled INT4 control overlay was also checked: its data is
`[0x200,0xF80)` and saved state `[0x220,0xF30)`; its 512-row control ranges fit.

The physical crash cause therefore remains unproven. The fix in this build
exposes each probe buffer boundary in the RSP ELF, adds a host-side ELF-symbol
and frozen-case-table bounds checker with rejection tests, and logs USB
`CASE_BEGIN` / `CASE_END` markers for every warmup and sample. Markers sit
outside `run_one()` and its timed intervals so a future HIL capture can name the
case where execution stops.

Audit locators: probe buffers and DMA/store sites are in
`benchmarks/n64/probe_rom1a/rsp_i4_probe.S:16-43,164-198,204-257,260-433`;
the CPU command drivers and case table are in
`benchmarks/n64/probe_rom1a/main.c:341-383,428-527,610-663`. The control
overlay's ranges are defined in `benchmarks/n64/kernels/rsp_scaled_i4.S:13-43`
and its batch DMA/store path at `401-737`. libdragon source-derived bounds are
from pinned revision
`trunk@e356bf3f56f7afbf7e5246329562f145965cfdfc`: `include/rsp_queue.inc:56-73`
documents overlay data and saved state, `include/rsp_queue.inc:352-382`
reserves the queue DMEM prefix, `include/rspq_constants.h:15` sets the queue
buffer to 0x100 bytes, and `include/rsp_dma.inc:42-65` documents 8-byte DMA
addressing and destination adjustment. These are source-derived layout and API
facts, not a physical diagnosis.

### Build and verification

Built from source commit `4bb7efa` with the native toolchain. ROM:
`/Volumes/NVM/Tensor64_work/probe_rom1a_20261019_v2c/probe_rom1a.z64`, 229,376
bytes, SHA256
`ca5fad4fa20e678c196bdfb34d08e056950b84d34ce8d894c408d898fe228c8c`.
The paired ELF SHA256 is
`5edc48f2cd47881c3934d8dbc305546d8fa220b5298894581720080de8bf38da`.
The ROM retains the `NZL` SRAM marker. The build manifest records both
artifacts and reports no physical upload or measurement.

The built-ELF audit covered all 12 manifest cases (96 probe ranges) and both
control shapes (16 scaled-kernel ranges). Host tests passed:

```sh
T64_PROBE_ROM1A_RSP_ELF=/Volumes/NVM/Tensor64_work/probe_rom1a_20261019_v2c_obj/rsp_i4_probe.elf \
T64_PROBE_ROM1A_SCALED_RSP_ELF=/Volumes/NVM/Tensor64_work/probe_rom1a_20261019_v2c_obj/rsp_scaled_i4.elf \
T64_MIPS_NM=/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-nm \
  /opt/anaconda3/bin/python3 -m pytest -q benchmarks/n64/probe_rom1a/
# 7 passed
```

### Physical HIL handoff

No console, cart, USB, or serial access was performed. The authorized operator
can run:

```sh
python3 scripts/run_probe_rom1a_physical.py \
  --build /Volumes/NVM/Tensor64_work/probe_rom1a_20261019_v2c \
  --output benchmarks/n64/results/physical-sc64/probe-rom1a-v2c-20261019 \
  --wait-lock 300 --session-limit 1200
```
