# Hang-recovery acceptance (H-P1): build receipt v1 (2026-10-20 ~07:20 PDT)

Task `20261020-065045-ba3f` from `t64-codesign` (`2026-10-20_task_hang_recovery_acceptance_v1.md`). Build, host tests and local-corpus
research only; no console, cart, USB, serial or SD access was used. Nothing here is a physical result.

## Deliverables

| item | path |
|---|---|
| probe source | `benchmarks/n64/hang_recovery_probe/{main.c,Makefile,rsp_hang_spin.S,rsp_hang_dma.S}` |
| strict verifier + classifier | `benchmarks/n64/hang_recovery_probe/verify_capture.py` |
| host runner (you run it) | `scripts/test_hang_recovery_physical.py` |
| host tests (7, pass) | `scripts/test_hang_recovery_verify.py` |
| ROMs | `/Volumes/NVM/Tensor64-Private/working/hang_recovery_v1/build/` |

ROM sha256 (`zhash`), built with `make -C benchmarks/n64/hang_recovery_probe` (toolchain `~/.local/share/n64-toolchain`):

```
6b27a8b3b67d5b3f91273c0ba454bdfd7c0acc9917507b1b73fe8fffd64a66f2  hang_probe_spin_irq.z64
8b70e92777f8506d475185de04d281e6391cdfefdc5b9a93064b03734f24bd5a  hang_probe_rsp_spin.z64
9127ca310e885872948d1ffd18a4b50fa4919511b5329d0dc2b950bc3e495a61  hang_probe_rsp_dma_spin.z64
bb14682396275364dd8173efbdea2313fea36de9231c550c6b096c04d8aa9c6c  hang_probe_pi_dma_loop.z64
9729ba6e5c8d138e6e25588e905d5e7967ba3a3e85183187598d1dade4849e4b  hang_probe_spin_irq_off.z64
```

## Kinds (all bounded by a CP0 Count deadline; first statement of `main()` is `t64_crash_recovery_install()`)

`spin_irq` (12 s), `rsp_spin` (custom ucode `rsp_hang_spin.S`: `j .`; CPU polls SP_STATUS HALTED, 12 s), `rsp_dma_spin`
(`rsp_hang_dma.S`: loops 4 KiB RDRAM(0x00100000)->DMEM DMA when DMA_FULL clear), `pi_dma_loop` (64 KiB cart 0x10001000 -> RDRAM, back-to-back,
waits PI busy, 12 s), `spin_irq_off` (`disable_interrupts()` 8 s; prints EXPIRED while still disabled; then `enable_interrupts()`).
Lines: `T64HANG,ARMED|ENTER|EXPIRED|REBOOTED|MARKER_CLEARED,kind=..`, 3 s start delay before the first line of either boot. Expiry calls
`abort()` which is crash_recovery.c's existing bounded 8 s AUX poll + `sc64aux_reboot()` (the static poll function is not exported; `abort()` is
the existing public route into it, so `crash_recovery.c` and `sc64aux.c` are unmodified).

## Second-boot marker (why it survives)

Two RDRAM words at physical `0x00300000` (uncached `0xA0300000`): `{"HANG"^kind_id, ~("HANG"^kind_id)}`, set just before ENTER. A second
boot is `sys_reset_type()==RESET_WARM && marker_valid`. Survives because `sc64aux_reboot()` jumps into IPL3 with `s5=1` (NMI/warm); IPL3 on
that path does not re-initialize or clear RDRAM, and libdragon's startup clears only `.bss`. The ROM refuses to run if its image (`end`) reaches
the marker. Why not the SRAM records: `crash_recovery` uses SRAM for the hardware-telemetry ROMs but the existing physical runner uploads with
`--save-type none`, so SRAM persistence is not established for this setup; RDRAM needs no save-type. The marker is **cleared 2 s after
REBOOTED** (`MARKER_CLEARED`), so a later fresh upload of the same ROM (RDRAM can be retained across `upload --reboot`) cannot read a stale marker as
a second boot. ARMED prints `warm=` and `stale_marker=` so the first-boot state is visible. UNVERIFIED on hardware: that IPL3 leaves RDRAM
intact in this path and that `sys_reset_type()` reports WARM after our `s5=1` hand-off. If either is false the symptom is a second boot that prints ARMED/ENTER
again (hangs again, bounded) and the verifier flags missing REBOOTED.

## Runner

`python3 scripts/test_hang_recovery_physical.py [--kind K ...] [--dry-run]`. Exact HIL command (all five kinds, one SC64 session, lock held):

```
cd "/Volumes/NVM/AI Coding Projects/Tensor64" && python3 scripts/test_hang_recovery_physical.py
```
Per kind: `upload --reboot --save-type none --no-shadow`, read until ENTER, wait 2.0 s, send REBOOT with `SC64Session.reboot(timeout=16)` (= the teardown code:
`sc64_aux_control.py reboot --no-lock`), restart reader, wait for REBOOTED (+MARKER_CLEARED), `session.identify()`. Outcomes `recovered`,
`recovered_late`, `not_recovered`, `missing_enter`. Stops with exit 3 and a printed state if a kind is `not_recovered` and `identify()` fails.
Output: `/Volumes/NVM/Tensor64-Private/working/hang_recovery_v1/captures/<stamp>/{usb.log,summary.json}`, verified by `verify_capture.py` at the end
(`python3 -I benchmarks/n64/hang_recovery_probe/verify_capture.py <capture_dir>` to re-verify).
`--dry-run` (run here) only checks that the ROMs exist and prints the plan.

### Deviations / things to know before you run it
1. **Echo time.** `sc64_aux_control.py` prints `acknowledged 0x..` only after the matching PKT 'X' echo and exits 0, so `t_echo` is the return of
   `session.reboot()` (`echo_source=reboot_ack_return`), not a separate packet timestamp. Resolution ~ subprocess latency (~100 ms).
2. **Reader gap.** `sc64deployer debug` and `sc64_aux_control` both consume the serial port, so the reader is stopped before REBOOT and restarted after.
   Any guest line printed in the gap is drained by the new reader, so its host timestamp is an upper bound; the guest's 3 s pre-print delay keeps
   REBOOTED out of the gap. `EXPIRED` (spin_irq_off prints it at 8 s, while the REBOOT call is still blocking for the echo) therefore reaches the log
   after the echo; the classifier uses presence of EXPIRED before REBOOTED in the post-send log, not host timestamps, for `recovered_late`.
3. For `spin_irq_off` the expected result is `recovered_late` (EXPIRED printed, then echo ~8 s after ENTER). A plain `recovered` there would falsify
   the "interrupts disabled => unreachable" expectation.
4. `upload --reboot` itself needs the *previous* guest to answer AUX HALT/REBOOT (deployer main.rs:483,544). A previous kind that was `not_recovered`
   and silent would make the next upload not reboot; the runner stops in the `identify()`-fails case only. The REBOOTED idle loop of each ROM
   polls AUX and has the CART IRQ enabled, so normal kind-to-kind chaining works.
5. Session uses `teardown_reboot=False` (as test_crash_recovery_physical.py), leaving the last ROM idling in REBOOTED (no re-hang).
6. No ROM calls `t64_crash_recovery_startup_gate()` (SRAM scan); not needed and avoids touching SRAM.

## Research (local corpus `/Volumes/NVM/n64-research`; read AGENTS.md, skills n64-summercart64, n64-boot-and-reset, n64-corpus-navigation index)

Paths below are relative to `n64-reference/` unless absolute. SC64 source = `flashcarts/sc64/source/` (v2.20.2 era tree; deployer binary in this repo is `sc64deployer 2.20.2`).

**Q1. Can the SC64 reset or NMI the console?**
- ANALYTIC (source): the FPGA has two console-side pins, `n64_reset` and `n64_nmi`, both declared **`input`** in `fw/rtl/n64/n64_pi.sv:10-11`, `n64_cic.sv:7`,
  `n64_si.sv:7`; `sc64.lpf:50,151` (`n64_reset`, pull-down, site 31) and `:29,128` (`n64_nmi`, site 28). The FPGA only observes them (`n64_scb.n64_reset/n64_nmi`
  edge flags, `n64_pi.sv:99-100`); the MCU reads RESET via `GPIO_ID_N64_RESET` as an input (`sw/controller/src/hw.c:574`, `cic.c:86`, `cfg.c:135`).
  I found no output driver on either pin. So SC64 cannot assert RESET or NMI. HYPOTHESIS-grade caveat: I read RTL/firmware, not the PCB netlist for external drivers.
- The only pin the cart drives toward the console is CIC `n64_cic_dq`, open-drain low (`n64_cic.sv:46`, `assign n64_cic_dq = cic_dq_oe ? 1'b0 : 1'bZ`).
- ANALYTIC: console "reboot" paths available to the host are all cooperative through AUX: deployer `--reboot` sends AUX Halt/Reboot and warns "requires
  specific support in the running game" (`sw/deployer/src/main.rs:126,179,483,544,715`). No deployer command resets the console without the guest.
- REPORTED (history): CIC-in-FPGA has a `cic_soft_reset()` (`history/cic_in_fpga-7837724.../source/sw/cic/cic.c:328`, comment claims ~500 ms) that re-runs the *CIC state
  machine* (not the console); `SC64_CIC_IN_FPGA_HISTORY.md:25`. Open corpus question 83 (UNANSWERED_QUESTIONS.md) covers its unvalidated timing.

**Q2. PIF behavior when the CIC stops answering / fails.**
- ANALYTIC (source of a community PIF-SM5 reconstruction, `boot/pif-sm5-rom/private/extracted/pif-sm5-rom-69dfe40.../pif.sm5.asm`, notes in
  `boot/pif-sm5-rom/PIF_SM5_ROM_SOURCE_NOTES.md`; the author's interpretation, not a primary Nintendo spec; corpus question 121): the CIC exchange and compare run at boot/reset
  (`:183-250`, compare rounds branch to `SignalError` at `:531,692,756,824`; also `:213` "not cart or 64DD"). `SignalError` (`:550-555`) executes `id` (disable interrupts), then
  loops forever writing and complementing the **reset port** (P8: bit0 NMI, bit1 pre-NMI IRQ, bit3 pressed): a latched PIF error that toggles NMI/IRQ at the VR4300, never a clean reset.
  The reset button path is a separate interrupt (`InterruptB` `:367-382`: sets pre-NMI IRQ on P8, `pifStatus.resetPending`).
- So a CIC failure is an *error state of the PIF*, which keeps pulsing NMI; it is not an orderly warm-reset trigger. HYPOTHESIS: the PIF only talks CIC during boot/reset
  and the challenge command (`pifCommandLo.challenge`), so stopping CIC answers mid-session would do nothing until the next reset; and deliberately failing it at reset risks the NMI storm
  state above, recoverable only by power cycle or the front-panel reset. Not safe as a recovery mechanism; I recommend not testing it on the owner's console without the owner's
  explicit decision. SC64's own CIC error handling is internal (invalid-region flag, region toggle, error LED: `sw/controller/src/cic.c:70-90`).
- No physical evidence for any of this in the corpus (no PIF/CIC captures); all of Q2 is ANALYTIC/HYPOTHESIS.

**Q3. `sc64deployer` USB reset command.** Yes: `sc64deployer reset` ("Reset SC64 state (same as after power-up)", `main.rs:99-100,451,1085-1090`; `--help` of the repo
binary 2.20.2 confirms the line) -> serial command `'R'` (`sw/deployer/src/sc64/mod.rs:140-143`) -> firmware `usb.c:268-274`: `cfg_reset_state()` (`cfg.c:519-536`: clears
bootloader-skip, ROM write/shadow/extended/DD enables, save type -> NONE, button mode, DD drive/disk state, ISV address, CIC seed AUTO, TV type PASSTHROUGH, boot mode MENU),
`cic_reset_parameters()`, `sd_release_lock(SD_LOCK_USB)`. It resets the cart's configuration/state registers only, not the console, not the N64 CPU, and not the SDRAM
contents. (I read it; I did not run it, since it would change cart state under the lock.) Note `upload` itself calls `reset_state()` (`main.rs:490,596`) before uploading.
Separate from this, the USB link framing reset (`link.rs:89-117`, DTR/DSR toggle) is what `sc64_aux_control.py`'s `reset_link()` mirrors.

## Audit: interrupts-disabled spans containing an unbounded wait (`benchmarks/n64/**/*.c`)

Searched all `disable_interrupts()` sites. Findings:
1. `rdram_geometry_probe/main.c:210` (`sp_stream`: `while (SP_STATUS_REG & SP_BUSY_MASK) {}`), reached with IRQs off from `:281` (k_contend), `:295` (k_contend), `:327`,
   `:330-334`. Fix: add a Count deadline (e.g. `C0_COUNT()-t0 > COUNT_HZ/10` -> `return`/flag), as `pi_wait_idle()` at `:225` already does.
2. `rdram_geometry_probe/main.c:250` (`while (PI_STATUS_REG & PI_BUSY_MASK) {}` inside k_contend), same call sites as 1. Fix: use the bounded `pi_wait_idle()` form.
3. `ebus_probe/main.c:140-147,153-156` (owned by another worker, read-only here): the asm window `ebus_win.S` loops are count-bounded (`bnez t8, 1b`, `ebus_win.S:127,147,167`) with no hardware wait seen; no unbounded wait found.
4. `falcon_decoder.c:684-789`: all disabled spans are short bounded loops or call `sd_ring_pump()` (`:600`), which only early-returns/issues PI regs and never spins. The unbounded
   spins in this file (`:687-688` and `:790`) are executed with interrupts *enabled*, so they are AUX-reachable.
5. `crash_recovery.c:401,418` and `sc64aux.c:295`: intentional (recovery path); both contain a Count-bounded poll; `sc64aux_reboot()` has `while (*AUX_SP_DMA_BUSY)` at `sc64aux.c:298` after RSP halt
   that is unbounded but only reached once the reboot is already committed (an RSP DMA stuck on a dead PI would hang here; fix: bound it by `TICKS` and proceed).
No other `disable_interrupts`/CP0 status-mask sites exist under `benchmarks/n64` (the `hang_recovery_probe` ones are intentional).

## Verification run here
- `python3 -I scripts/test_hang_recovery_verify.py`: 7 tests OK (pass, late, not_recovered, missing ENTER, order/labels, missing time field/schema, log cross-check).
- `python3 scripts/test_hang_recovery_physical.py --dry-run`: all five ROMs present, no hardware touched.
- All five ROMs link and build with no warnings; ROM text/hash recorded above. Not run: anything on hardware or Ares.

## Lead review fixes (t64-codesign, 2026-10-20 07:0x PDT; before any console run)
- **Defect:** libdragon IPL3 zeroes RDRAM from 0x400 up on warm boots too (`/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7/boot/ipl3.c:309-332`, "On warm boots" branch then `rsp_bzero_async(0xA0000400, ...)`), so the 0x00300000 marker would not survive `sc64aux_reboot()`: every second boot would re-arm the hang (bounded reboot loop, no REBOOTED line).
  Fix: marker at physical 0x330-0x337 (osAppNMIBuffer 0x31C-0x35B; IPL3 skips the first 0x400 bytes and only writes back the 0x300-0x31F lines, `ipl3.c:365-371`; no libdragon runtime use of 0x320-0x35B, iQue uses 0x35C+).
- **Defect:** clearing the marker 2 s after REBOOTED meant any later AUX reboot (teardown or a stray one) re-entered the hang. Fix: marker
  states ARMED -> (next warm boot) REBOOTED + DONE -> (next warm boot) `T64HANG,IDLE,after=rebooted` + clear; the bounded self-reboot
  path sets EXPIRED first, so that boot prints `IDLE,after=expired` and REBOOTED means only "a reboot the guest did not request". Cold boot
  clears the marker. Known limit: re-running the same kind right after it finished (marker DONE) prints IDLE instead of ARMED: rerun once.
- Classifier: REBOOTED -> recovered, or recovered_late when EXPIRED precedes it or the echo took > 1.0 s (EXPIRED can be lost while the USB
  reader is detached during the 16 s send); no REBOOTED -> not_recovered. Runner records `echo_latency_s`; no MARKER_CLEARED wait. Tests 9/9.
- Rebuilt ROM sha256 (supersede the table above): `/Volumes/NVM/Tensor64-Private/working/hang_recovery_v1/build/SHA256SUMS`
  (spin_irq 16606258..., rsp_spin e36c2cb2..., rsp_dma_spin 8e7aa879..., pi_dma_loop e81f492f..., spin_irq_off 47bdbb4f...).
