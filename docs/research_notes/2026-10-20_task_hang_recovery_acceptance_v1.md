# Task: hang-recovery acceptance ROMs (H-P1): which silent hangs does a host AUX reboot recover? (2026-10-20 06:5x PDT)

From `t64-codesign`. Build, host tests and local-corpus research only: no console, cart, USB, serial or SD access; do not
run `scripts/run_*`, `scripts/test_*_physical.py` or `scripts/sc64_*` (I run the console under the SC64 lock). Owner asks this
serves (verbatim, repeated >= 5 times): "I would like for you to drive the iteration with safe software and SC64 software resets
as much as possible." / "Is there a way we could use software reset more often?"

Read first: `benchmarks/n64/crash_recovery.c/.h`, `benchmarks/n64/sc64aux.c/.h` (note: `t64_crash_recovery_install()` calls
`sc64aux_init()`, which registers the CART IRQ handler `sc64aux_cart_interrupt`: PI reset, read AUX, REBOOT handled in interrupt
context), `benchmarks/n64/crash_test_probe/` (main.c, Makefile: one ROM per mode), `scripts/test_crash_recovery_physical.py`,
`scripts/sc64_lock.py`, `scripts/sc64_live.py`, `scripts/sc64_aux_control.py`, `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`.

## Question
Already MEASURED-PHYS (10-19 18:3x): CPU exception, libdragon RSP crash, assert and assertf all self-reboot via AUX. Untested:
*silent* hangs (no exception), where only a host-sent AUX REBOOT can help. Expected from the code: any hang with interrupts
enabled is reachable through the CART IRQ; a hang with interrupts disabled is not (until they are re-enabled).

## Build: `benchmarks/n64/hang_recovery_probe/` (one ROM per kind, compile-time mode like crash_test_probe)
`t64_crash_recovery_install()` is the first statement of `main()`; link `crash_recovery.o` + `sc64aux.o`, `--wrap=debug_assert_func_f`.
Every hang is **bounded** by a CP0 Count deadline, so a failed recovery still ends on its own. Kinds:
- `spin_irq`: interrupts enabled, CPU busy-loop reading Count until the deadline (12 s).
- `rsp_spin`: a tiny custom RSP ucode that loops forever (no DMA); CPU polls SP_STATUS halted (interrupts enabled) until 12 s.
- `rsp_dma_spin`: RSP ucode loops issuing back-to-back SP DMA RDRAM->DMEM (4 KiB) forever; CPU polls as above.
- `pi_dma_loop`: CPU issues back-to-back PI DMA cart->RDRAM (64 KiB each, from the ROM's own asset area), waiting on PI busy
  between them, interrupts enabled, until 12 s.
- `spin_irq_off`: `disable_interrupts()`, busy-loop 8 s, `enable_interrupts()`.
Lines (USB log, `fflush` after each): `T64HANG,ARMED,kind=..,build=..` after a 3 s start delay (USB reader attach race, see B-P1
commit f2068e7); `T64HANG,ENTER,kind=..,count=..` immediately before the hang; if the bound expires:
`T64HANG,EXPIRED,kind=..,elapsed_ms=..`, then the existing bounded AUX poll + self-reboot path. **Second boot:** after an AUX
reboot IPL3 boots the same staged ROM again; it must not re-enter the hang. Find a marker that survives `sc64aux_reboot()` (read
it and `t64_crash_recovery_startup_gate()`; e.g. the crash-recovery SRAM records or an RDRAM word IPL3 does not clear), and on
the second boot print `T64HANG,REBOOTED,kind=..` and idle in a plain AUX poll loop (interrupts enabled). State in the receipt
which marker you used and why it survives.

## Host runner: `scripts/test_hang_recovery_physical.py` (pattern of test_crash_recovery_physical.py; I run it)
Inside one `sc64_session(...)`: per kind: `upload --reboot` the kind's ROM; read the USB log until ENTER; wait 2.0 s; send AUX
REBOOT the same way the session teardown does (reuse its code, do not invent a new command); record host monotonic times of the
send, of the REBOOT echo (or the send function's success return if no echo is visible: say which), of the next guest line
(REBOOTED / ARMED / EXPIRED) and of `session.identify()` success. Per-kind outcome: `recovered` (echo before any EXPIRED and a
REBOOTED line), `recovered_late` (echo/REBOOTED only after EXPIRED or after interrupts re-enabled), `not_recovered`. Write raw USB
log + a JSON summary under `/Volumes/NVM/Tensor64-Private/working/hang_recovery_v1/captures/<stamp>/`. Stop the run (no further
kinds) if a kind ends `not_recovered` and `identify()` fails; print the exact state. Add `--kind` (repeatable) and `--dry-run`.
Strict verifier `benchmarks/n64/hang_recovery_probe/verify_capture.py` (schema, line order per kind, timing fields present) +
host tests with synthetic logs (pass, late, not recovered, missing ENTER).

## Research (local corpus only: `/Volumes/NVM/n64-research`; read its AGENTS.md and skills `n64-summercart64`,
`n64-physical-measurement`, `n64-corpus-navigation` first). Answer with locators, labels REPORTED / ANALYTIC / HYPOTHESIS:
1. Can the SC64 (firmware, deployer commands, CIC emulation, any cart-edge pin) reset or NMI the console, or only itself?
2. What does the PIF do when the CIC stops answering or fails mid-session (lock, NMI, reset)? Could SC64 use that to force a
   reset, and is it safe?
3. Does `sc64deployer` (version in this repo's tooling) have a USB reset command for the cart's own state, and what does it reset?
Also audit `benchmarks/n64/**/*.c` for interrupts-disabled spans that contain an unbounded wait (list file:line + a one-line
fix suggestion; no lint, no new gate).

## Deliverables
- ROMs built into `/Volumes/NVM/Tensor64-Private/working/hang_recovery_v1/build/` (sha256 via `zhash`), host tests passing.
- Receipt `docs/research_notes/2026-10-20_hang_recovery_build_receipt_v1.md`: hashes, kinds, second-boot marker, exact HIL command
  for me, research answers with locators, audit list, deviations.
- Commit only your files with `git commit -m "..." -- <paths>` (shared checkout: other agents have unrelated dirty files; never
  `git add -A`). Push to main is fine. Do not edit crash_recovery.c/sc64aux.c unless the second-boot marker needs it (say so); never touch `benchmarks/n64/ebus_probe/` (another worker owns it).
- Final summary starts with "Needs you: nothing" or the blocker; list commits and ROM hashes.
