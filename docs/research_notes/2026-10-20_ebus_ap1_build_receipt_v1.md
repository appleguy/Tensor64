# EBUS 9th-bit probe A-P1: build receipt (2026-10-20, ~07:3x PDT)

**Lane:** H/C · **Worker:** Claude Sonnet 5.5 · **Task:** `2026-10-20_task_ebus_ap1_probe_v1.md` (from `t64-codesign`)
**Status:** build + host tests only. No console, cart, USB, serial or SD touched; no `scripts/run_*` / `sc64_*` run. **Nothing here is MEASURED-PHYS.** The only behavioural evidence is the ares model (EMULATOR) in the predictions note; the synthetic logs in the tests are model output, not captures.

## Artifact

| | |
|---|---|
| ROM | `/Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/build/t64_ebus_probe.z64`, 196,608 B |
| sha256 (`zhash`) | `3b49de11cfd8c49d254200ee11e923b5188386e1a88dd399b6cd3053a3421c85` |
| build id | `dce68a5f5-0f09689061f3` (source commit `dce68a5`, clean tree, 0 compiler warnings) |
| ELF sha256 | `97154e4082053c837cc3de67729a2e4e438745b7de44ba95d48e484898028acd` |
| case list | 245 windows, sha256 `8755679b02b572c38fc95b97241059e2033bcf9eab23a80ff85ebcd41ea02fa1` |
| other build outputs | `build_receipt.json`, `case_list.json`, `window_audit.json`, `window_objdump.txt` in the same dir |

Source: `benchmarks/n64/ebus_probe/` (`main.c`, `ebus_win.S`, `gen_cases.py`, `Makefile`, `verify_capture.py`, `test_verify_capture.py`), `scripts/build_ebus_ap1_probe_v1.py` (refuses dirty sources, runs the audit, refuses to publish if the audit fails), `scripts/audit_ebus_windows.py`. `crash_recovery.c`, `sc64aux.c` and `hang_recovery_probe/` untouched.

## Case list (least to most risky, 5 repetitions each, one 16-byte slot per repetition in the 4 KiB buffer at phys `0x00500000`)

| Case | Windows | What |
|---|---|---|
| c0 | 5 | EBUS on / readback / off, **no RDRAM access** |
| c1 | 20 | normal uncached `sw` of `0x00000001`, `0x00010000`, `0xFFFFFFFF`, `0` to a word, then EBUS `lw` (preds a, b) |
| c2 | 80 | normal `sw 0xA5A5A5A5`; EBUS `sw` nibble 0x0-0xF + EBUS `lw` in one window; `pre`/`post` data dwords logged (preds c, d) |
| c3 | 75 | EBUS `sw` nibble 0xA / 0x5 / 0xF, then 4 x (normal `sb 0x81` to byte k, EBUS `lw`) (pred e) |
| c4 | 50 | `ld` after normal `sd`; `lh` +0/+2; `lb` +0..+3; EBUS `sd`, `sh`, `sb` each with EBUS read-back of the same width |
| c5 | 15 | timing: 1,024 EBUS `lw`, 1,024 `ld`, 1,024 `sw` (Count read inside the window, XOR accumulator; the `sw` loop ends with one EBUS read so buffered stores drain before Count; pred f) |

## Safety checklist (task rules 1-7)

1. `t64_crash_recovery_install()` is the first statement of `main()` (`main.c`); Makefile links `crash_recovery.o` + `sc64aux.o` and wraps `debug_assert_func_f`.
2. Before any window: `SP_STATUS` halt written and polled (halted, no DMA busy/full, else `ERROR,rsp_not_halted_and_idle`), `PI_STATUS & 3` polled idle, `AI_CONTROL = 0`, `VI_CONTROL = 0` (single write, then 50 ms and readback, as in B-P2 v2), no `display_init`/rspq/audio init. One `SAFE` line records all of it and the verifier rejects the capture if any is wrong. `MI_MODE` bit 8 must be clear before every window (else `ERROR`).
3. Nine hand-written routines in `ebus_win.S` (`.set noreorder`), every one 32-byte aligned (task asked 16), 60-64 B (the three timing loops 176-180 B), well under 512 B. `window_audit.json` (generated from the ELF with `nm -S`/`objdump`, builder fails if any check fails) proves per routine: no `sp/fp/gp`, no `jal/jalr/bal/cache/syscall/trap/mtc0/ll/sc`, load/store base registers only `a0` (parameter/result block), `t7` (MI_MODE), `t0`/`v0` (the target address inside the buffer). The only RDRAM accesses at addresses derived from the buffer are KSEG1 (`0xA0500000 + off`); `main.c` rejects any unaligned or out-of-slot offset before the window; the case list is host-tested for alignment and `off < 0xF00`. The test buffer holds only the probe's own data (phys `0x00500000`; the ROM refuses to run unless `heap_end` < `0x00400000` and the stack frame >= `0x7E0000`, same logic as B-P2); it is zeroed through KSEG1 only after dropping stale cache lines (`data_cache_hit_invalidate` of its KSEG0 alias). The parameter/result block is `g_blk_storage` (128-B aligned, own cache lines, written back/invalidated once, then only accessed through its KSEG1 alias). Interrupts are disabled by `disable_interrupts()` around dry-dry-real in `run_window()`. Excerpt (all 12 routines are in `window_objdump.txt`):
   ```
   == ebus_wr_w @ 800005c0 size 64 bytes, mem bases ['a0', 't0', 't7']
     ld t0,0(a0) ; ld t1,8(a0) ; ld t2,16(a0) ; ld t3,24(a0) ; lui t7,0xa430     # params, EBUS still off
     sw t1,0(t7) ; lw t4,0(t7)          # MI_MODE set EBUS, readback (bit 8 recorded)
     sw t3,0(t0) ; lw t5,0(t0)          # EBUS write then read, uncached KSEG1
     sw t2,0(t7) ; lw t6,0(t7)          # MI_MODE clear EBUS, readback
     sd t4,40(a0) ; sd t6,48(a0) ; sd t5,56(a0) ; jr ra ; nop   # results, after EBUS is off
   ```
4. Each window is `run_window(fn, addr, wval, iters, dry_addr)`: two dry calls of the **same routine** (same instruction path; `MI_MODE` is written with only the boot low-7 bits so no EBUS command bit is set; the dry accesses go to the scratch slot `0xF00..` or, for the timing loops, 2 iterations at the buffer start), then the real call. The only code between the second dry call and the real call is a few stores to the uncached parameter block inside `run_window`; the audit checks that `run_window`'s I-cache index range (lines 336-344 of 512) does not overlap any routine (lines 36-71), assuming the VR4300 16 KiB / 32-B-line direct-mapped I-cache. **Not proven on hardware:** there is no I-cache residency probe in the ROM; a miss inside a real window would be the freeze case, so this is the residual risk.
5. Window shape is exactly: set EBUS, read MI_MODE back, few uncached accesses into registers, clear EBUS, read MI_MODE back, results stored through `a0` afterwards (audit enforces "no `a0` store before the last `MI_MODE` read"). One `PRE` line before and one `WIN` line after every window (245 pairs), `fflush(stderr)` after each, so the last line shows the hang location. If a clear readback still shows bit 8, the ROM retries the clear once in a toggle window, then prints `ERROR,ebus_stuck_on` and idles.
6. Order is c0 (toggle only) -> c1 -> c2 -> c3 -> c4 -> c5 (timing last).
7. After the last window: `FINAL` line (MI_MODE bit 8 clear, `VI_CONTROL == 0`), `END,status=passed,windows=245,crc32=...`, `DONE,status=passed`, then the same AUX idle/poll loop as the geometry probe (waits for the host reboot; the runner's `sc64_session` teardown sends it).

## HIL command (for `t64-codesign`)

Run once, on the console, with the owner's reset button reachable (a freeze cannot be cleared by AUX):

```
cd "/Volumes/NVM/AI Coding Projects/Tensor64" && python3 scripts/run_rdram_probe_physical.py \
  --rom /Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/build/t64_ebus_probe.z64 \
  --expect-sha 3b49de11cfd8c49d254200ee11e923b5188386e1a88dd399b6cd3053a3421c85 \
  --done-prefix 'T64EBUS,DONE' --session-limit 180 \
  --output /Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/capture_$(date +%Y%m%d-%H%M%S)
python3 benchmarks/n64/ebus_probe/verify_capture.py --log <capture>/usb_log.txt \
  --receipt /Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/build/build_receipt.json [--partial] -o <capture>/summary.json
```

The generic runner needs **no change**: it already takes `--done-prefix`, treats `T64EBUS,ERROR` as the error token (derived from the prefix), and stops on `AUX_IDLE`. Expected runtime ~10 s plus the 3 s start delay. Use `--partial` after a failed/hung run to get the hang location and the (g)=MISS summary. The verifier prints `FAIL: ... HANG {...after_pre_seq...}` without it.

## Verifier and tests

`python3 -m unittest test_verify_capture` in `benchmarks/n64/ebus_probe/`: 12 tests pass. They build synthetic logs from a small hidden-bit model (`ares` = hidden bits mirror data, EBUS write overwrites data; `decoupled` = EBUS touches only hidden bits) and check: full pass + scoring of (a)-(g) (all HIT under the ares model, decision CLOSE_PART_A); decoupled model gives (d) and (e) MISS and decision PROCEED_TO_A-P2; missing WIN line reports the hang location; `--partial` summary with (g) MISS; dropped WIN, CRC corruption, build-id mismatch, ERROR line, EBUS bit still set after clear (FAIL), EBUS bit not set after set (window marked invalid and excluded from scoring), slow timing -> (f) MISS; case-list/header consistency. The scoring of (d) has three states (overwritten / survived / mixed); mixed or missing data gives decision INDETERMINATE rather than a guess.

## Source locators for EBUS semantics

- Register bits: Nintendo RCP header `MI_SET_EBUS 0x0400`, `MI_CLR_EBUS 0x0200`, `MI_MODE_EBUS 0x0100` (private IPL3 tree, `include/PR/rcp.h:403-424`, cited from the predictions note, not re-read here).
- ares `a776c509bdec` (`/Volumes/NVM/n64-research/n64-reference/emulators/ares/source/ares-a776c509bdec/ares/n64/`): `mi/io.cpp:9` (MI_MODE read bit 8), `:54-55` (write bits 9/10), `mi/bus.hpp:4-5` (uncached read -> `ebusRead`), `:82-83` (`ebusWrite`), `:99,120,130-131` (cached access in EBUS mode -> `ebusFreeze`, "console hangs"), `rdram/rdram.hpp:61-79` (`ebusRead`: nibble in bits 3:0, Half/Byte are shifts of that nibble, Dual = nibble<<32 | nibble), `:104-121` (`ebusWrite` writes data **and** `ebusScatter`), `rdram/hidden.hpp:3-8,37-60` (nibble/scatter), `:15-35` (normal-store update rule). Label: EMULATOR; no physical EBUS measurement exists.
- libdragon trunk-e356bf3f56f7: no EBUS use (grep, as in the predictions note).

## Deviations and caveats

- Routines are 32-byte aligned, not just 16 (one I-cache line); the three timing loops are 176-180 B.
- `MI_MODE` set/clear values are `0x400 | low7` / `0x200 | low7` (low 7 bits of the boot value, i.e. the repeat-length field written back unchanged) instead of the bare `0x400` / `0x200`, so a write cannot alter the repeat length; EBUS-relevant bits are exactly as specified.
- Dry runs use a scratch slot (`0xF00`) rather than the real address, because a dry write routine performs a normal store and would otherwise change the data word and hidden bits before the real EBUS write (it would confound prediction (d)). Same instruction path, different address.
- Normal `sw/sd/sb` setup stores are **uncached** KSEG1 stores (no write-back interaction; that belongs to A-P2).
- Extra EBUS width coverage beyond case list item 4 (`sh`/`sb` with same-width read-back) and an extra nibble pair for case 3 (0xA, 0x5, 0xF); the `sw` timing loop ends with one EBUS read so Count includes draining the stores (adds one read latency to 1,024 accesses).
- AUX idle after DONE is the geometry probe's unbounded wait for the host reboot (the runner's session teardown performs it), not a time-bounded poll. A crash still uses the unchanged bounded crash-recovery path, **which cannot run if the freeze happens while EBUS is on**.
- Score definitions I chose where the note was loose: (a) all valid 32-bit EBUS reads in c1-c3 are <= 0xF; (b) exact nibbles 0x3 / 0xC for the two named stores in all reps; (c) read-back == written nibble in all c2 windows; (d) data word after the window == written nibble in all windows = "overwritten", == pre-window data in all = "survived"; (e) nibble changes at some step of the 0xA sequence in every rep (exact ares trajectory also reported); (f) median ticks/access and hidden MB/s (0.5 B per `lw`, 1 B per `ld`) both inside the note's ranges; (g) complete log with END passed.
- Host-only: not run in ares (EBUS timing and freeze behaviour there would not be physical evidence anyway).

## Addendum 2026-10-20 07:3x PDT (t64-codesign): rebuild with the fixed sc64aux ISR

**Reason:** SC64 protocol section 4 rule R3. The ROM above was built before `f9f8d2a`, whose CART-IRQ ISR fix (wait <= 50 ms for PI
DMA, then PI reset, then ID handshake <= 10 ms) is what makes a host AUX reboot reliable (hang-recovery acceptance `248ae2d`,
capture `hang_recovery_v2/captures/20261020-071955`). Probe sources (`main.c`, `ebus_win.S`, `gen_cases.py`, `Makefile`) are
unchanged; only the linked `sc64aux.c` differs. The old build in `build/` is kept as is and is **not** to be run.

| | |
|---|---|
| ROM | `/Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/build_v2/t64_ebus_probe.z64`, 196,608 B |
| sha256 (`zhash`) | `fe15e31c3f7baa1a8ea22f698151553ae5f7bfa7db29d4b6743d0c1569324020` |
| build id | `79d3bdedf-abdc1a3ea091` (HEAD `79d3bde`, probe and sc64aux sources clean, `dirty: false`) |
| ELF sha256 | `c636be3e237513c5e6a00f91b427883df9d4151ae23be77fcf67f0125eb94152` |
| case list | 245 windows, sha256 `8755679b...02fa1` (identical to the first build) |
| window audit | `ok: true`, no problems, sha256 `90215959...ae8b1`; every routine at the same address and I-cache lines as the first build (`ebus_*` lines 36-71, `run_window` 336-344, no overlap) |

Checks rerun: `scripts/build_ebus_ap1_probe_v1.py` (guard + clean-source check + audit) and
`python3 -m unittest test_verify_capture` in `benchmarks/n64/ebus_probe/` (pass). Predictions (a)-(g) stay as frozen in `d63a9fd`.

HIL command for the one run (owner selector 06:4x: "Run ~9:00 AM", reset window ~9:15 AM PDT):

```
python3 scripts/run_rdram_probe_physical.py \
  --rom /Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/build_v2/t64_ebus_probe.z64 \
  --expect-sha fe15e31c3f7baa1a8ea22f698151553ae5f7bfa7db29d4b6743d0c1569324020 \
  --done-prefix 'T64EBUS,DONE' --session-limit 180 \
  --output /Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/capture_<YYYYmmdd-HHMMSS>
python3 benchmarks/n64/ebus_probe/verify_capture.py --log <capture>/usb_log.txt \
  --receipt /Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/build_v2/build_receipt.json [--partial] -o <capture>/summary.json
```
