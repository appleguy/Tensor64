# Lead console recipe — Q6 overlap pilot, HOST / UNCLEAN preparation

This eight-block pilot asks whether cartridge-to-RDRAM transfers overlap RSP
vector work. It is diagnostic only: no timing or speed claim follows. The
Source Worker does not use the console. This recipe may be used only by the
Lead after the host bundle is committed and the runner's live guard accepts it.
Do not start at or after **2026-10-29 18:00 UTC**. The emulator is a functional
check only; a missing or failed emulator completion does not block this
console recipe, and must be reported plainly.

1. Before the live guard, commit the runner, lock readback change, verifier,
   state comparator, tests, preregistration and hash file, build receipt, and
   exact ROM. The committed receipt binds the ROM, ELF, map, RSP ELF/object,
   weights, toolchain files, source files, preregistration and helpers by
   SHA-256. Run `make host-check` and `python3 dry_run.py`; save their output.
   Keep the immutable run bundle and all raw files under
   `/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-integrated-SCO-168/<session>/`.
   Record console and region, Expansion Pak, cartridge identity, firmware and
   gateware hashes or explicit `unknown`, nominal Count clock, and no external
   calibration. No GPU or model data is involved.
   The preregistered state comparator (policy v2, amendment 1) accepts changes
   in the whole current-control field of every chip's MODE register (mask
   `0x00C0C0C0` as read) and in RI_REFRESH bit 16, and records but does not
   compare the REF_ROW word of every chip. This is the whitelist the accepted
   masked boundary matrix used (commit `2ab63b0d`, SCO-188), not a mask taken
   from a capture's values. Policy v1 (four bits only, REF_ROW compared) rejected
   the first Q6 capture (session `bb0c4b76-51bf-49c1-b092-55a18f6d8793`); that
   capture stays rejected. Every other bit of all 45 words must match boot.
2. Run the strict physical runner from the canonical checkout. It uses the
   Lead-owned `t64-n64-runner` acquisition lane and the shared
   `scripts/sc64_lock.py:sc64_session` context for upload, capture, readback,
   and park readback. The output directory is create-only. Do not invoke the
   disabled legacy `rsp_multipos_i4_probe/run_console.py --execute` runner.
   **Amendment 2:** this build sets PI DOM1 to (5,4,15,0) inside the guest, after
   the boot snapshot and until before the end snapshot, and restores the boot
   values (64,18,7,3) before the end snapshot, the capture write and the DONE
   line. A readback mismatch after setting ends the run as failed evidence.
   Nothing about firmware, voltage, power, Pak timing or RI settings changes.
3. In that lock session, the runner uploads with the established deployer
   argument vector: `sc64deployer -p <verified FTDI port> upload --reboot
   --save-type sram --no-shadow <absolute q6_integrated.z64 path>`. It sends no
   extra AUX reboot after upload. Crash recovery is installed by the ROM as
   its first executable line.
4. Before the passive USB listener starts, the runner creates `usb_raw.bin`
   exclusively, writes `T64RUNNER,SESSION,id=<fresh UUIDv4>` as its first
   line, flushes and fsyncs it, and saves the same UUID in `run_meta.json`.
   The runner then waits up to exactly 900 seconds from listener start for
   one matching START and one exact successful DONE record. No AUX, SRAM,
   cartridge readback, debug command, SD or save access occurs while the guest
   is timing. Do not impose a shorter completion window. Timeout and partial
   output remain failed evidence; do not retry automatically.
5. Acceptance requires exactly one line matching
   `T64QI,DONE,build=<64 lowercase hex>,token=<16 lowercase hex>,ok=1,cases=672,bytes=581128,saved=1`,
   after exactly one matching `T64QI,START` line. A crash, duplicate, malformed,
   incomplete, or `saved=0` line is rejected and remains failed evidence.
6. Only after DONE, still under the same lock, the runner reads the full
   4,194,304-byte staged ROM, separately reads 581,128 bytes at cartridge
   offset `0x00200000` (PI address `0x10200000`), and downloads SRAM for the
   32-byte mailbox at offset zero. It preserves unedited `rom_readback.bin`,
   `capture.bin`, the full save readback, `mailbox.bin`, and a separately named
   `rom_readback.normalized.z64`. The normalized image is made by replacing
   only `[0x00200000, 0x00200000 + 581128)` in the raw readback with the original
   ROM bytes. The raw capture must match the ROM readback payload; every byte
   outside that reserved interval must match the original ROM exactly. Both
   readback images and all captures are hashed.
7. Normal session teardown uploads the pinned stock park ROM with `--reboot`
   and reads it back before releasing the lock. The readback must match the
   pinned stock digest. The runner records the readback and teardown transcript.
   Firmware, voltage, power, Pak timing and RI settings are not changed. A
   wedge follows the Lead's existing recovery policy; this recipe authorizes
   no power cycle.
8. `run_meta.json` is the original live-runner receipt. After park teardown,
   the runner writes `run.json` using
   `run_receipt.template.json` / schema `tensor64.q6-integrated-run.v1`, binding
   the UUID, live token, raw USB/capture/mailbox hashes, raw and normalized ROM
   readbacks, build and preregistration hashes, helper hashes, start time, quiet
   window, lock record, apparatus fields, and verified park readback.
9. Run offline:

   ```sh
   python3 verify_capture.py /private/session/capture.bin \
     --run /private/session/run.json --build build_receipt.json \
     --output /private/session/verified-host.json
   ```

   The verifier rejects missing, duplicate or reordered cases; altered work;
   stale tokens; wrong ROM, save, mailbox or helper hashes; any changed state bit
   outside the policy-v2 masks; readback differences outside the one
   reserved interval; changed boot RI/Pak/PI readbacks; missing overlap
   opportunity; and negative null subtraction. Even PASS is HOST verification
   of a PHYS diagnostic capture; `physical_acceptance=false`. No speed, quality,
   clean-data or independent-review claim follows.
