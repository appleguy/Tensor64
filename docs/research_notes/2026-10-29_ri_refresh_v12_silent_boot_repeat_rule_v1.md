# RI_REFRESH clean 52->51: repeat rule after the silent v12 boot (written before the repeat)

Label: HOST decision note, UNCLEAN, no independent review. Written 2026-10-29 before any further boot.

## Observation being answered

Boot 3 (2026-10-29 22:34:08Z, ROM `de247a84...`, source commit `7d37e824`, capture `captures/ri_refresh_v12`) produced no guest
output in 570 s: the raw capture holds only the deployer's own `[Debug]: Started` line, no `T64LADDER,START`, and no
register write happened. Boots 1 and 2 (other ROMs of the same profile) printed `START` within 4 s. After the session
the park ROM `019da4e5...` read back with a matching hash and `diagnose` reported SC64 USB and N64 AUX alive (22:46Z).
Cause of the silence: not established. It may be the ROM, the boot, or the launch order.

## Repeat, once, same ROM

- Rebuilt at the same commit into `ri_refresh_v13`; ROM sha256 is identical (`de247a84...9906`), so the build is reproducible
  and the repeat boots the same bytes. Capture directory `captures/ri_refresh_v13` (create-only).
- Spec unchanged: `2026-10-29_ri_refresh_clean_52_to_51_spec_v1.md`. Stop the whole phase on the first integrity, timeout,
  crash or restore failure. Boot values restored by the ROM; park ROM readback after.

## Predictions fixed now

1. `T64LADDER,START` appears within 30 s of the reboot. (If the guest is healthy this is near certain: three earlier ladder
   boots printed it in under 5 s.)
2. If START appears, the phase runs to its own DONE or to a recorded stop; no claim about RI_REFRESH is made before the
   strict verifier has passed on the capture.
3. If START does not appear within 100 s: no second repeat. The next console action is the known-good Pak slow-control ROM
   `e505cc54...` (which printed START and passed strict at 21:58Z) as a control for the launch path; no further RI boots until
   that control prints START. A silent control means the console or launch path, not the ROM, and goes to the owner as a
   RESET request, not a retry loop.

No firmware, voltage, power-cycle or Pak setting is changed by this plan.

## Addendum, written 22:56Z before the repeat boot has ended and before any control boot

The repeat (ROM `de247a84...`, capture `captures/ri_refresh_v13`, started 22:48:20Z) printed no `START` after 7 minutes.
Prediction 1 above failed, so the silence is reproducible and tied to this ROM (or to the console state it finds), not a
one-off. The island/stack layout of v12 is the same as v11 in kind (text end 0x8001d690, bss end 0x80026030, stack top
0x801f0000, all inside the island limits), so a layout-limit exit before START is not the explanation.

Control (prediction 3): the old Pak ROM `e505cc54...` cannot be re-run under its own receipt because the committed ladder
sources have changed since it was built. A rebuild of the same profile at HEAD, `pak_slow_control_v11`, ROM
`093ccfe3b3e83a8e952e0067ce6f821de3504fe3fbb7d2d266677689dfb4fe74`, has the same section sizes as v10 (text 112,248; data
26,452; bss 8,392) and so is the closest available control. Prediction for it: `START` within 10 s. If it prints START the
console and launch path are healthy and the fault is in the RI_REFRESH ROM; I then bisect the ROM host-side before any
further RI boot. If it is silent too, the console needs a RESET (owner card), no retry loop. The control writes a Pak MODE
field exactly as the accepted 21:58Z run did (restored four times, strict PASS), so it adds no new risk class.
