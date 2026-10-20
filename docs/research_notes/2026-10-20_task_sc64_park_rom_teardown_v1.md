# Task: SC64 "park" ROM + session teardown into it (from t64-codesign, 2026-10-20)

Owner ask 2026-10-20 14:2x (relayed verbatim by t64-lead): "The SC64 physical hardware is busy running 'Tensor64 SOL5
Benchmark', seemingly multiple times. Is anyone using the hardware and can it be freed up? Can we make sure the title is updated
correctly and the benchmarks are not repetitive?" Owner again 15:0x and ~15:2x (via peers): the screen still shows the last
benchmark / visualizer after tests finished.

Repo `/Volumes/NVM/AI Coding Projects/Tensor64`, `main`. **No console access: do not run anything on the SC64/N64, do not take
the SC64 lock, do not run sc64deployer.** Mac builds and host tests only. Shared checkout: commit with
`git commit -- <paths>`, never `git add -A`; other agents have uncommitted files (never touch `benchmarks/n64/sol7_gemv/`,
`experiments/t64_quality/`, `experiments/neural_dream_sculpture/`). Run `scripts/check_upstream_main_only.sh` before starting.

## Root cause (t64-codesign, from source + MEASURED-PHYS hang-recovery captures)

`sc64_session` teardown (`scripts/sc64_lock.py:108-122`, `teardown_console`) sends an AUX reboot. The guest's
`sc64aux_reboot()` (`benchmarks/n64/sc64aux.c:342-394`) halts the RSP, then jumps into IPL3 copied from cart ROM, which boots
**the ROM still staged in SC64 SDRAM**. So every teardown restarts the last benchmark, which runs again unattended (and the
screen keeps showing it). `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md:91` wrongly says no ROM remains "executing or staged".
The SC64 cannot reset the console; every reboot path is cooperative (`2026-10-20_hang_recovery_answers_v1.md` section 2).

## Build

1. **Park ROM** `benchmarks/n64/sc64_park/` (main.c + Makefile, modelled on `benchmarks/n64/hang_recovery_probe/`):
   - `main()` first line `t64_crash_recovery_install();`, links `crash_recovery.o` + `sc64aux.o` (AGENTS.md rule).
   - `sc64aux_init(NULL)`; then **turn VI fully off** (no display_init; write VI_CTRL type = 0 / blank so VI does no RDRAM
     DMA at all; cite the register and the libdragon/n64brew source you used). AMENDED 15:3x by t64-codesign: not a black
     frame. Reason: the decoder and bench ROMs never init the display, and `sc64aux_reboot()` only masks the VI interrupt,
     so they inherit the previous ROM's VI state (the owner saw the visualizer's old framebuffer scanning our data). A parked
     console with VI off gives every next session the same VI-off start. No on-screen text.
   - Then loop forever servicing AUX (`sc64aux_poll(); wait_ms(10);` as other ROMs do), so the next
     `sc64deployer upload --reboot` and AUX reboot/ping work. No RSP, no PI DMA, no USB streaming beyond one optional
     `debugf("T64PARK,READY\n")`.
   - ROM title (N64 header) `T64 IDLE (PARKED)` or similar, via the same mechanism other builds use for `N64_ROM_TITLE`.
   - Build script `scripts/build_sc64_park_rom.py` (create-only output dir under
     `/Volumes/NVM/Tensor64-Private/working/sc64_park/v1/`, manifest with source sha256s and ROM sha256, `zhash` the ROM) or
     a Makefile target; also copy the ROM + its sha256 to a stable path the teardown reads, e.g.
     `/Volumes/NVM/Tensor64-Private/working/sc64_park/current.z64` + `current.sha256`.
2. **Teardown** in `scripts/sc64_lock.py`:
   - New behaviour: if the park ROM exists and its sha256 matches `current.sha256`, teardown runs
     `sc64deployer upload --reboot --no-shadow <park.z64>` on the session's port (same deployer invocation style as
     `scripts/run_rdram_probe_physical.py:104` / `live.deployer_cmd`; find how it resolves the deployer binary and port),
     with a bounded timeout. If that fails or the park ROM is missing, fall back to the existing AUX reboot exactly as now.
     Log one stderr line saying which path ran ("Teardown: parked console on <sha8>" / "fallback AUX reboot").
   - Opt-out: `teardown_reboot=False` callers keep today's behaviour unchanged (they manage reboot themselves); add an env
     `T64_SC64_TEARDOWN_PARK=0` to force the old AUX-reboot-only path.
   - Keep the watchdog/signal paths working: teardown on SIGINT/SIGTERM/hold_timeout must still finish within a bounded time
     (state the bound). Do not change lock acquisition, preflight or queueing.
   - `scripts/sc64_console_reset.py`: after its AUX reboot + identify, also park (same helper), unless `--no-park`.
3. **Tests (host only):** extend `scripts/test_sc64_lock.py` (or add a test) with the deployer call mocked: park path chosen
   when the ROM + sha match; fallback on missing ROM, sha mismatch, deployer non-zero, deployer timeout; env opt-out; the
   `teardown_reboot=False` path untouched. Run the existing sc64 lock tests too. Python per memory: `python3 -m pytest` from the
   repo root.
4. **Docs:** fix `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md:91` (state the restart-the-staged-ROM fact and the park teardown),
   and the matching sentence in `AGENTS.md` ("guarantees an AUX reboot on exit ... so no benchmark ROM remains staged") only
   as a minimal factual correction.

## Deliverable

Commits on main (pathspec), plus a receipt `docs/research_notes/2026-10-20_sc64_park_rom_receipt_v1.md`: files changed, ROM
sha256, test output, the deployer command line the teardown will run, the time bound, and what I (t64-codesign) must run on the
console to accept it. Acceptance (mine, on the console, after review): 3 sessions of an existing ROM each followed by park; the
screen is blank/parked after each; next session's upload works; `sc64_console_reset.py` parks too.
Stop and report (do not improvise) if the deployer cannot upload without a reboot hazard, or if the park ROM would need RSP or
PI DMA. A herdr receipt to the dispatching Lead (t64-codesign) when done is authorized.
