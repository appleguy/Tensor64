# Lead-only console recipe — HOST dry run, UNCLEAN

This recipe has not been executed. The Source Worker has no console assignment.
`python3 dry_run.py` verifies local artifacts and prints this document; it has no
device imports, no execution option, and rejects `--execute`.

The Lead must first supply a separate console assignment, complete the functional
emulator gate through an authorized CPU-only path, and resolve or explicitly retain
the strict raw state comparator's diagnostic limitations. This ROM is an eight-block
pilot, not a calibration or confirmatory build. SCO-155's broader staged mechanism
panels are not implemented here. Do not initiate a session at or after
2026-10-29 18:00 UTC.

1. Outside the lock, pin the commit, build receipt, ROM/ELF/map, verifier, oracle,
   preregistration and every host helper. Run `make host-check` and `python3
   dry_run.py`. Save their output. Store the immutable run bundle under
   `/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-integrated-SCO-168/<session>/`.
   Record console/region, Expansion Pak and cartridge identity, firmware/gateware
   hashes or explicit `unknown`, nominal Count clock and no external calibration.
   No GPU or model data is involved.
2. Use the existing Lead-owned `t64-n64-runner` acquisition lane and the shared
   `scripts/sc64_lock.py:sc64_session` context for the entire upload/capture/readback
   and park sequence. A printed command is not a lock receipt. Keep teardown park
   enabled, with its digest-pinned stock idle ROM. Do not invoke the disabled
   legacy `rsp_multipos_i4_probe/run_console.py --execute` runner.
3. The upload argument vector inside that session is the established deployer
   path `dist/summercart64_payload/host-tools/sc64deployer`, `-p`, the session's
   verified FTDI port, `upload`, `--reboot`, `--save-type`, `sram`, `--no-shadow`,
   and the absolute path to `q6_integrated.z64`. Do not add an AUX reboot after
   upload. The ROM itself installs crash recovery as its first executable line.
4. Before starting the USB listener, create a fresh UUIDv4, write and fsync the
   first line `T64RUNNER,SESSION,id=<uuid>` to `usb_raw.bin`, and persist the same
   UUID in the live runner receipt. Start the passive USB listener. The guest
   sends no USB output during the matrix. Make no AUX, SRAM, cartridge readback,
   debug command, SD or save access while the guest is timing. Do not impose an
   invented short completion deadline from the analytic stage predictions:
   CPU input preparation and scalar oracle validation are outside the reported
   timers and can dominate wall time. Use a bounded 900-second acquisition window
   within the session's declared hold timeout. A timeout is failed evidence;
   preserve it and do not rerun until fast or correct.
5. Require exactly one live `T64QI,DONE,build=<64 hex>,token=<16 hex>,ok=1,
   cases=672,bytes=581128,saved=1` line (the actual line has no spaces/newline after
   commas). It appears only after all timing, final state reads and durable writes.
   Do not treat crash, incomplete or saved=0 output as completion. Record the live
   generation token from the matching live `T64QI,START` line in the run receipt.
   START follows a fixed three-second listener-attachment delay and precedes
   admission; no further transport occurs until DONE. An incomplete matrix stops on its first
   output/hash/canary/timeout failure and remains rejected.
6. Only after DONE, use the Lead runner's existing read-only SC64 host protocol
   to read the full 4,194,304-byte staged ROM, the 581,128 bytes at cartridge
   SDRAM offset `0x00200000` (`PI 0x10200000`), and the 32-byte SRAM mailbox.
   Save unedited bytes as `rom_readback.bin`, `capture.bin`, `mailbox.bin`.
   The ROM deliberately writes its own reserved capture region after timing.
   Reconstruct the pre-execution image by replacing ONLY the reserved capture
   payload interval `[0x00200000,0x00200000+581128)` with the original ROM's bytes, and require
   exact equality for every other byte, including unused capture capacity and
   every weight byte. Require the raw readback's written payload to equal
   `capture.bin`. Retain the
   original readback and a separately named normalized derivative. Hash both.
   This is a post-run upload-integrity check with an explicitly writable region,
   not a claim that raw post-run ROM bytes equal the uploaded image.
7. In the same lock session, let normal teardown upload the pinned park ROM with
   `--reboot`; verify its readback matches the stock park digest. Record park
   restoration before releasing the session. Never change firmware, voltage,
   power, Pak timing or RI settings. A wedge follows the Lead's recovery policy;
   this recipe authorizes no power cycle.
8. Save `run.json` using schema `tensor64.q6-integrated-run.v1` with fields from
   `run_receipt.template.json`. This is an adapter beside the original live
   runner receipt; preserve that original too. Bind the session UUID, live token,
   raw/USB/mailbox hashes, exact ROM and normalized readback hashes, the unedited
   readback path, build/preregistration hashes, UTC initiation time, quiet-window
   evidence, lock receipt and park restoration. Never populate these from an old
   run or a synthetic fixture. The verifier checks exact bytes and marker/token
   association, but cannot authenticate an operator's apparatus description.
9. Run offline:

   ```sh
   python3 verify_capture.py /private/session/capture.bin \
     --run /private/session/run.json --build build_receipt.json \
     --output /private/session/verified-host.json
   ```

   The verifier rejects missing/duplicate/reordered cases, altered work, stale
   tokens, mismatched readback, wrong hashes, changed boot RI/Pak/PI readbacks,
   missing overlap opportunity and negative null subtraction. It retains raw
   ticks and exports paired null subtraction separately. Even PASS remains a
   HOST verification of a PHYS diagnostic capture; `physical_acceptance=false`.
   No speed, quality, clean-data or independent-review claim follows.

The host-memory readback adapter must be supplied by the Lead's existing runner;
this task deliberately provides no executable device-access runner. If that runner
cannot read the three regions under one session, stop with that exact capability
gap. Do not switch to an unprotected serial utility.
