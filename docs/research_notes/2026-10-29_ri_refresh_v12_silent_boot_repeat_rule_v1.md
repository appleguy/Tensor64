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
