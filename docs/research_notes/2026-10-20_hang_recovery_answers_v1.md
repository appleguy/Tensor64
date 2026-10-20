# Hang recovery: what a software reset covers (2026-10-20, t64-codesign)

Owner ask (O-052, asked repeatedly): "I would like for you to drive the iteration with safe software and SC64 software
resets as much as possible." / "Is there a way we could use software reset more often?"

**Answer.** Yes. The host AUX reboot (`sc64_session` teardown, or `scripts/sc64_aux_control.py reboot`) now recovers every
silent hang we tested in which the CPU keeps interrupts on, without the owner, in about 50-80 ms. One kind was broken (CPU
streaming from the cart with PI DMA: the reboot was lost 3 of 4 times) and is fixed in `benchmarks/n64/sc64aux.c` (f9f8d2a).
A spin with interrupts off is recovered as soon as interrupts come back on. The reset button is still needed only when no
guest code ever services AUX again (see below); the SC64 cannot reset the console itself.

## Hang table

All MEASURED-PHYS on the Mac Pro console + SC64 under the HIL lock, strict verifier OK. Acceptance capture (fixed ISR, v4):
`/Volumes/NVM/Tensor64-Private/working/hang_recovery_v2/captures/20261020-071955` (summary.json, usb.log, ROM_SHA256SUMS;
predictions frozen in f9f8d2a: `2026-10-20_hang_recovery_predictions_v4.json`). Ack = host send -> matching AUX echo
(includes ~40-50 ms Python process start; the guest echoed 0.7-12 ms after the write, per `--trace`). Next line = first guest
line after the reboot; the probe ROM waits 3.0 s before printing, so the reboot itself takes <= ~0.13 s.

| Hang kind (probe kind) | Recovered by AUX reboot? | Ack / next line | Status |
|---|---|---|---|
| CPU spin, interrupts on (`spin_irq`) | yes (v1 1/1, v4 1/1) | 68 ms / 3.12 s | no owner needed |
| CPU polling a stalled RSP (`rsp_spin`) | yes (v1 1/1, v4 1/1) | 59 ms / 3.11 s | no owner needed |
| CPU polling an RSP looping on SP DMA (`rsp_dma_spin`) | yes (v1 1/1, v4 1/1) | 51 ms / 3.10 s | no owner needed |
| CPU waiting on back-to-back 64 KiB PI DMAs (`pi_dma_loop`) | legacy ISR: 1 of 4 (v1 0/1, v2 0/1, v3 1/2); fixed ISR: 3/3 | 56-73 ms / 3.11-3.12 s | **fixed in software** (f9f8d2a) |
| PI DMA with 1 ms idle gaps (`pi_dma_gap`) | legacy 2 of 3; fixed 1/1 | 79 ms / 3.13 s | fixed (same change) |
| CPU spin with interrupts off for 8 s (`spin_irq_off`) | late: v1 1/1, v4 1/1; served when interrupts re-enable | 5.96 s / 9.00 s | no owner if the span is bounded (rule R1) |
| CPU exception, libdragon RSP crash, assert, assertf | yes, 4/4 (acceptance 2026-10-19 ~18:3x, crash_recovery.c + `--wrap=debug_assert_func_f`) | n/a | no owner needed |

Prediction residuals: v1 (a776c79) 8/9 hit, H4 "pi_dma_loop recovered, p .85" missed and led to the fix; v2 (986967c) and
v3 (bb8a88d) scored in their JSON files; v4 acceptance (f9f8d2a) 10/10 hit, including "hs_reads == 1 in all 3 pi_dma_loop
runs" (the wait lets the DMA finish, so the reset meets an idle PI).

## The PI DMA failure and the fix

The SC64 CART IRQ handler (`sc64aux_cart_interrupt`) resets the PI so it can read the AUX register even behind a stuck
transfer. When the reset cut an in-flight cart DMA, the first PIO read after it came back wrong, either open bus
`0x00180018` (the AUX address's low half, repeated) or `0x00000000`. The handler echoed that value, cleared the IRQ and
dropped the REBOOT. The host trace shows it (v2 capture `20261020-071258`): SC64 accepted the write (`CMP X` at 0.6 ms),
then the guest echoed `00180018` at 0.8 ms. The 8 s crash poll never saw the message because the IRQ was already cleared.
Firmware path: `sw/controller/src/usb.c:384` ('X' writes REG_AUX) -> `fw/rtl/mcu/mcu_top.sv:977` (one-cycle aux_irq) ->
`fw/rtl/n64/n64_cfg.sv:111` (latched while unlocked) in the SC64 source mirror
`/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/source/`.

Fix (default in `sc64aux.c`, knobs `SC64AUX_IRQ_DMA_WAIT_MS=50`, `SC64AUX_IRQ_ID_HANDSHAKE_MS=10`): wait up to 50 ms for the
PI to go idle, then reset it, then re-read SC64's ID until it answers (up to 10 ms), then read AUX. Each guard alone
recovered 3/3 (v2+v3). The handshake alone needed exactly 2 reads every time (the first read after a mid-DMA reset is
always wrong here). It covers single DMAs longer than the 50 ms wait. Masking the CART IRQ and calling `sc64aux_poll()`
between DMAs also works (2/2).

## What still needs the reset button, and why

1. **A guest that never services AUX again**: interrupts left off with no bound, or a loop that masks the CART IRQ and
   never polls. The pending CART IRQ is only served when interrupts return (`spin_irq_off`: ack exactly at the 8 s window
   end). Rule R1 prevents this.
2. **The SC64 cannot reset or NMI the console.** `n64_reset` and `n64_nmi` are FPGA inputs only
   (`fw/rtl/n64/n64_pi.sv:10-11`, `n64_cic.sv:7`, `n64_si.sv:7`, `sc64.lpf:29,50`); the MCU reads RESET as an input
   (`sw/controller/src/hw.c:574`). `sc64deployer reset` (serial 'R', `usb.c:268-274` -> `cfg.c:519-536`) resets cart
   configuration only. Every host reboot path is cooperative through AUX (`sw/deployer/src/main.rs:126,179,483,544`).
   Caveat: read from RTL and firmware, not the PCB netlist.
3. **CIC is not a reset path.** The only console-facing pin the cart drives is CIC DQ (`n64_cic.sv:46`). A CIC failure sends
   the PIF into an error loop that keeps pulsing NMI/IRQ, not a clean reset (PIF SM5 ROM notes,
   `boot/pif-sm5-rom/PIF_SM5_ROM_SOURCE_NOTES.md`; ANALYTIC, no capture). Not used.
4. **No code runs at all**: a bus or RCP wedge that stalls the CPU itself, a hang before `t64_crash_recovery_install()`,
   or a ROM built without crash_recovery/sc64aux. Not tested, by design. The one owner reset in this lane (2026-10-19
   ~17:5x, ROM 1a v2b RSP crash) came before the RSP-crash recovery acceptance; its cause was not isolated.
5. **ROMs built before f9f8d2a** keep the legacy handler and can lose a reboot during PI DMA. Rebuild them before
   their next console run.

## Rules for probe authors

These rules are also in `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md` section 4.
- R1: bound every interrupts-disabled span with a CP0 Count deadline; on expiry, re-enable interrupts and fall through to
  `abort()` (bounded AUX poll, then self-reboot).
- R2: give every hardware wait (SP/PI/SI busy, RSP flag, semaphore) a Count deadline, even with interrupts on.
- R3: build with the current `sc64aux.c`. Long PI DMA streaming is AUX-safe with it. Do not mask the CART IRQ; if a loop
  must, call `sc64aux_poll()` between transfers.
- R4: keep hang-test state that must survive `sc64aux_reboot()` in RDRAM 0x31C-0x35B (osAppNMIBuffer); libdragon IPL3
  zeroes RDRAM from 0x400 on warm boots (`boot/ipl3.c:332`).
- R5: to see whether a stuck guest answered, run `sc64_aux_control.py reboot --trace`. `CMP X` means SC64 took the write; a
  non-matching `PKT X` means the handler ran but read a wrong value.

## Open audit items (rule violations found, not yet fixed)
- `benchmarks/n64/rdram_geometry_probe/main.c:210,250`: unbounded SP/PI busy waits reachable with interrupts off (R1).
  Bound them before that probe's next console run.
- `sc64aux_reboot()`: `while (*AUX_SP_DMA_BUSY)` after the RSP halt is unbounded. It is reached only once the reboot is
  committed. Bound it at the next `sc64aux.c` change (needs a console re-check).
