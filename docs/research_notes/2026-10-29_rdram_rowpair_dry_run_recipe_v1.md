# RDRAM row-pair dry-run console recipe

**DRY RUN ONLY.** This task authorizes host build and preregistration only. The worker did not acquire the SC64 lock, upload a ROM, start a USB listener, or run this recipe. The Tensor64 Lead owns any later console session.

This is the execution order for a later Lead-run session; the existing geometry/RAS runner does not currently accept the new row-pair receipt, so this document does not claim an executable row-pair runner exists.

## Before the session

1. Use the locally built ROM and committed build receipt from this issue. Confirm the local ROM SHA-256, byte count, build ID, and case-list SHA-256 match `docs/research_notes/2026-10-29_rdram_rowpair_build_receipt_v1.json`. Keep the ROM and other build artifacts outside Git.
2. Confirm the pinned park ROM and SHA-256 file exist at the paths used by `scripts/sc64_lock.py`: `/Volumes/NVM/Tensor64-Private/working/sc64_park/current.z64` and `current.sha256`. Do not proceed if the pin is absent or mismatched; the standard session teardown must be able to park the console.
3. Create a new, exclusive raw-capture directory under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-rowpair/<UTC-session-id>/`. Keep the raw USB bytes, timestamped display log, upload/readback logs, readback ROM, run metadata, and verifier output there. Do not reuse or overwrite an earlier directory.
4. Through the established Lead-controlled path, run the repository guard and acquire `sc64_session` with the normal preflight ping. Identify the console and SC64, and confirm the boot stock readbacks match the expected stock setup before proceeding. The probe itself reads the boot/end PI DOM1 and static RI fields; it writes none.

## Session ordering

The verified RAS runner ordering is: lock and preflight → identify/select port → upload ROM → create and fsync an exclusive UUID-marked raw file → start the byte-mode listener → wait for guest `DONE` and `AUX_IDLE` → stop listener and close raw capture → dump uploaded ROM bytes → compare readback size and SHA-256 → strict offline verification. This order is implemented in `scripts/run_rdram_probe_physical.py`; the raw-marker-before-listener rule is also documented in `benchmarks/n64/rdram_ras_probe/README.md`.

1. Upload the exact local `.z64` with the established SC64 deployer command (`upload --reboot --no-shadow`) inside the held session. Save the tool output and record the uploaded ROM SHA expectation.
2. After upload succeeds, create the raw file exclusively and fsync its UUID marker. Only then launch the byte listener. Preserve child bytes unchanged in `usb_raw.bin`; write the timestamped `usb_log.txt` separately.
3. Capture until both `T64RDRAMROWPAIR,DONE,status=passed` and `T64RDRAMROWPAIR,AUX_IDLE,ready=1` arrive. Preserve every row, including the Count calibration and end readback. If any guest error, timeout, or missing terminal marker occurs, close and retain the failed raw artifacts; do not retry under this preregistration.
4. Stop the listener and close the raw artifact before performing the ROM readback. Dump the same byte count from SC64 SDRAM address `0x00000000` to `uploaded_rom_readback.z64`; require exact byte-count and SHA-256 equality with the local ROM.
5. Extract the guest payload after the UUID marker without modifying the original `usb_raw.bin`. Run the strict verifier against that payload, the build directory’s `case_list.json`, and the committed build receipt. Keep the verifier JSON and all raw files in the private directory.

## Restore and stop conditions

The probe only writes scratch RDRAM and VI configuration for the final calibration; it has no RI or PI timing writes. Require the verifier to accept unchanged static boot/end PI DOM1 and RI timing readbacks. If they differ, preserve evidence and stop.

Exit through the normal `sc64_session` teardown with park enabled. Confirm the teardown reports the pinned park ROM upload, not the AUX-only fallback. Do not restart the row-pair ROM. If park upload fails, stop and hand control to the Lead; do not initiate a second console operation from this recipe. This returns the console to the shared idle/park ROM while retaining the stock timing state.

No measurement, upload, lock acquisition, timing-field write, firmware change, power cycle, or console verification was performed for this task.
