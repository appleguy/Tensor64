# Lever10 bounded Ares SD fixture

The emulator-only, two-position prefill fixture completed off and on with the queue-size repair described below. The two post-step `state.x` CRCs match: `c04ae5a8` and `08381c7c`. The on guest reported 40 and 80 cumulative actual quantization-shadow calls, respectively, with zero mismatched groups and 40/80 control calls. Both arms recorded all 16 expected `(position, j, LBA, entry)` lookups, successful reads and one SD job per step. The validator and its result are [check_emu_fixture.py](check_emu_fixture.py) and [fixture-verdict-20261113.json](fixture-verdict-20261113.json). CRC equality is not a byte-for-byte proof of full model state, and these positions do not request logits or sample tokens. This is not the original unmodified ROM passing.

## Fixture and provenance

The build script takes disposable copies of the frozen off/on staged source and filesystem; it validates every staged source hash against [fixture-source-inputs.json](fixture-source-inputs.json), every filesystem file against the prior [input provenance](guest-input-provenance-20261113.json), and the whole bank against SHA-256 `ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc`. The bank is read-only, the prompt asset hash is pinned, and each extracted 512-byte sector is hashed in the [fixture receipt](fixture-receipt-20261113.json). After the builds and runs the bank, both original source trees, and both original filesystem trees were rehashed and still matched their pins. No bank bytes are committed here. The off/on fixture header hashes match. The source pins preserve the exact source differences: the two main/core files and Makefiles, plus the three added on-probe files.

The guest computes its own `x5r_lookup` values from the real prompt, retains SD-hold job scheduling and row decoding, and calls a fixture reader that supplies only the 16 sectors for positions 0 and 1. It returns failure for an unlisted LBA. It copies to the uncached alias and the existing guest invalidation follows. The emulator fixture explicitly skips `cart_init` and SD bring-up/geometry; it does not model SC64 commands, SD, DMA timing, a partition, or card errors. It enables ISViewer for telemetry and emits per-read and per-step records; it stops after two successful steps. The runtime and source changes are confined to generated copies under a new lever10 directory, with an `l10-emulator-fixture-*` ROM build ID. The physical sources and ROMs are untouched.

## Queue failure and scoped repair

An earlier on fixture using the unmodified staged shadow probe loaded all eight position-0 sectors but failed at the first `rspq_wait`: Ares reported `RSP CRASH`, `rspq_syncpoint_wait` timeout, and the current overlay as `rsp_l10_guest`. See the [raw failure log](fixture-unrepaired-on-20261113.log) and [receipt](fixture-unrepaired-receipt-20261113.json). The overlay declares 12-byte `QuantSums` and `NoDma` commands, but `guest_probe.c` submits two 32-bit words per command. The queue dump places a following command immediately after those two words; the 12-byte descriptor therefore consumes a word belonging to the next command. This is a strong explanation for the timeout, supported by the following intervention, not a physical diagnosis.

With explicit `--repair-queue-size`, the builder adds a third zero word to both command submissions **only in the disposable on fixture**. The repaired guest completes and performs the shadow comparisons reported above. This result does not show that the original shadow guest works.

Following that experiment, the source `guest_probe.c` was corrected to submit the same third zero word for both commands; staging copies that source into future builds. The fixture evidence above is from the separately patched frozen source, not an execution of a newly built physical ROM. Physical execution, cache coherence, dynamic fit, and timing remain unverified.

## Checked-in probe rerun

The fixture was rebuilt with `--current-probe`, which stages the checked-in
`guest_probe.c` byte-for-byte into the otherwise pinned on fixture. The
receipt and validator bind that staged file to SHA-256
`c83abd2971180f9a1761a9b35202b97817f1817605f27bc2daf688335c5deeaf`.
Both Ares arms completed: 16 matching sector reads, 80 shadow calls, zero
mismatched groups, and matching post-step CRCs `c04ae5a8` and `08381c7c`.
See [receipt](fixture-current-receipt-20261113.json),
[verdict](fixture-current-verdict-20261113.json), and raw
[off](fixture-current-off-20261113.log) and [on](fixture-current-on-20261113.log)
logs. The generated ROMs and staged trees remain under the local untracked
`emu-fixture-current-20261113` directory. This is still the fixture with
substituted SD sectors and no real cartridge initialization; it is not an
execution of a physical ROM or a physical cache/timing result.

The logs retain Ares cache diagnostics: the off run emitted one PI and 256 SP cached-destination warnings; the on run emitted 229 SP warnings. These are unresolved emulator diagnostics; this run does not prove cache coherence on hardware. The on/off CRC and shadow comparisons are observations despite those warnings. The logged guest Count and wall times are diagnostic only, not physical performance measurements.

## Reproduce

Requires the preserved `fresh-validation-20261113-175936` staged builds, the locally pinned bank, the native libdragon toolchain, and the local Ares build described in GUEST_PARTIAL.md. Each command creates or uses only local files, no console or network. Pick a fresh output path; the builder refuses an existing directory, verifies the inputs, and bounds each make at 300 seconds.

```sh
L=codesign/binding_chain_750/lever10
python3 "$L/build_emu_fixture.py" "$L/NEW_FIXTURE" --repair-queue-size
python3 "$L/run_guest_ares_fixture.py" "$L/NEW_FIXTURE/off/build/e2e_decoder_v1.z64" > /tmp/l10-off.log 2>&1
python3 "$L/run_guest_ares_fixture.py" "$L/NEW_FIXTURE/on/build/e2e_decoder_v1.z64" > /tmp/l10-on.log 2>&1
python3 "$L/check_emu_fixture.py" "$L/NEW_FIXTURE" /tmp/l10-off.log /tmp/l10-on.log
```

The runner uses the headless Ares core, removes `ARES_N64_GPU_RDP`, checks Vulkan remains disabled and uses software RDP. It stops on the two-position marker or a reported crash, 20,000 `cpu.main()` calls, 180 seconds, or a 200-second subprocess bound. A crash or timeout returns nonzero. The validator checks ROM hashes, guards, read records, step records and cumulative shadow counts; it rejects missing completion, mismatch groups, and failed or different lookups. Negative checks for a changed LBA, a nonzero mismatch, and a missing completion marker all failed as intended. Five existing guest staging/wrapper tests passed in the preceding bounded slice; this slice also compiled the Python tools and built and executed both fixture ROMs. Actual raw successful logs are [off](fixture-off-20261113.log) and [on](fixture-on-20261113.log).
