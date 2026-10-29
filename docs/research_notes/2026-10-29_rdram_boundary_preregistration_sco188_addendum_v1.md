# SCO-188 RDRAM boundary matrix preregistration addendum

**Evidence label: HOST / UNCLEAN.** This addendum records a source change, host tests, a ROM build, and a receipt preflight. No console, SummerCart64, upload, lock, or physical run was used by this worker. There is no independent review and no timing claim.

## State comparison policy

The matrix records the same 35 readable words at boot, after every case, and at end. Compare every bit to the boot value except the following masks:

| Word | Exact ignored mask | Reason |
| --- | --- | --- |
| RDRAM MODE register 3, chip IDs 0, 2, 4, 6 | `0x00C0C0C0` in each as-read word (bits 6, 7, 14, 15, 22, 23) | The CC current-control field is represented in these positions after native-word byte swapping. |
| RI_REFRESH at `0xA4700010` | `0x00010000` (bit 16 only) | The refresh-bank bit is documented as dynamic for this capture. |

No other bits are masked. This includes auto-current, DELAY, RAS_INTERVAL, MIN_INTERVAL, RI_REFRESH bits 0–15 and 17–31, other RI_CONFIG/RI fields, and all PI fields. For each masked word the ROM counts the number of per-case samples whose masked bits differ from that word's boot value. Raw words remain in the capture; the verifier checks the counter against those samples. A masked difference is reported but does not stop the matrix.

**Rationale and evidence classes:** The prior SCO-164 three-boot zero-store capture is **PHYS** evidence for this specific console/session: 4 of 1,120 bits changed, in the listed MODE CC positions and RI_REFRESH bit 16; the other 1,116 bits were stable. It does not establish behavior across consoles or all operating conditions. See [`2026-10-29_rdram_state_stability_result_sco164_v1.md`](2026-10-29_rdram_state_stability_result_sco164_v1.md), commit `1baeb9ce`. The **source-derived** CC placement is libdragon preview `39d0d6096130836a65710da6730290701d060272`, `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/preview-39d0d6096130/boot/rdram.c:197-213` (`CCVALUE`), whose native fields are `(bit0<<30 | bit1<<22 | bit2<<14 | bit3<<31 | bit4<<23 | bit5<<15)`. The observed as-read words `0x064080c0` and `0x0640c080` decode to CC 29 and 30 respectively and match the six as-read positions above. The RI bit label is **emulator-source** evidence from R64Emu `5d95a7cacbcae483d1a3f4865297813843c1e26e`, `/Volumes/NVM/n64-research/n64-reference/emulators/r64emu/source/r64emu-5d95a7cacbca/src/ri.rs:61-76`; it is not physical validation. The RI register names and offsets are also checked against libdragon `boot/minidragon.h:150-153` at the same preview revision.

The ROM labels `0xA470000C` RI_SELECT, `0xA4700010` RI_REFRESH, `0xA4700014` RI_LATENCY, and `0xA4700018` RI_ERROR. These are name corrections only; addresses and raw words are unchanged. The verifier accepts the prior shifted labels at those same addresses, canonicalizes them, and marks them as legacy. Existing captures remain parseable; their old labels do not change the bytes or prove the corrected interpretation.

## Stop rule and interpretation

Any unmasked readable-state difference, store/guard mismatch, PI timeout, or other existing fatal case condition stops the run before the next case, as before. Preserve the partial raw capture and runner metadata. Do not retry automatically: the Lead must inspect and classify the stop first. A new stop implicating an unmasked bit or an incomplete/ambiguous capture requires a documented cause and a new preregistration decision before another attempt; do not silently widen masks or reuse this pass criterion.

A strict pass would show that this one captured boot completed all 1,089 matrix cases with no observed unmasked readable-state drift or existing fatal condition, and would report masked-bit activity. It would not prove that masked bits are harmless, establish behavior on other consoles, validate hidden or unreadable state, demonstrate long-term stability, or make any timing/performance claim.

## Host build and checks

Build command:

```sh
python3 scripts/build_rdram_geometry_probe_v1.py --suite boundary --output /Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_boundary_sco188_v1
```

The host build used GCC 16.2.0, produced 1,089 cases, and reported zero compiler warnings. The **HOST** ROM is `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_boundary_sco188_v1/t64_rdram_geometry.z64`, 671,744 bytes, SHA-256 `8a94d5da03f672272eed8255e903f236125579f670eb15b5811f0cbcdfdf16b9`. This differs from both the original `02f13129…` build and the unmasked rebuild `f16b1972…`.

The receipt is `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_boundary_sco188_v1/build_receipt.json`, schema `t64_rdram_geometry_build_v1`, SHA-256 `7e5589d253f0e00797ccaa3e1431d0afcc9569089761f7b8fb2fafbb1d706850`, build ID `e35906d70-a710bd953404-boundary`, source commit `e35906d7019c9006471b4a20e1eadc91625d4c06`, and `dirty=false`.

Host tests: `python3 -m unittest discover -s benchmarks/n64/rdram_geometry_probe -p 'test_*.py'` → `Ran 37 tests ... OK`. Synthetic tests toggle all six ignored MODE bits on chips 0, 2, 4, and 6 and RI_REFRESH bit 16, check the per-word counters, and reject unmasked DELAY, RAS_INTERVAL, MIN_INTERVAL, RI_REFRESH bits 0–15 and 17–22, RI_CONFIG, PI, and other MODE changes. The physical runner's `validate_geometry_build_receipt` accepted this receipt and matching ROM in a read-only preflight. No runner session, lock, USB access, upload, or console operation was invoked.

## Lead handoff: one full-matrix boot

Run from the canonical Tensor64 checkout when the Lead is ready:

```sh
set -o pipefail && python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_boundary_sco188_v1/t64_rdram_geometry.z64 --expect-sha 8a94d5da03f672272eed8255e903f236125579f670eb15b5811f0cbcdfdf16b9 --done-prefix 'T64RDGEO,DONE' --output /Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-boundary-sco188-v1/lead-run-01 --build-receipt /Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_boundary_sco188_v1/build_receipt.json --purpose 'SCO-188 one-boot RDRAM boundary and PI CRC matrix' --session-limit 600 --wait-lock 300 2>&1 | tee /Volumes/NVM/Tensor64-Private/working/physical-sc64/rdram-boundary-sco188-v1/lead-run-01-session.log
```

For teardown evidence, preserve the full terminal/session log and `run_meta.json`. Record `upload_readback.status`, readback SHA-256 and byte count; raw capture SHA-256; strict verifier result; and the exact final teardown line showing whether the pinned park ROM was read back or the runner used its AUX fallback (including the fallback reason). Do not describe AUX fallback as a park-ROM restore. Keep raw capture private under `/Volumes/NVM/Tensor64-Private`. This command is a Lead handoff only; this worker did not execute it.
