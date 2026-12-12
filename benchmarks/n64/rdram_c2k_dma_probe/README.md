# R1 and C2K DMA pressure, v2

HOST or EMU checks cover correctness. No physical throughput, bank conflict, CPU compute, or VI-free claim follows. See `preregistration.json` for the prospective comparison. The TV remains active. RI and RDRAM timing are untouched. The PI Domain 1 default is **E3fix-ceea59df 5/3/15/0**. The operator must verify gateware independently. ROM register readback cannot identify it.

## Why replace v1

The proposed long run outgrew its source by over a megabyte, checked only a prefix, overloaded a destination field as a mask and ran serial streams in the three-way case. The v1 checkout and local files survive in workspace recovery under `codesign/checkouts-20261211`. V2 generates the entire 1,370,496-byte asset from a fixed seed, uses disjoint guarded addresses inside a checked allocation, and never uses a power-of-two mask for a non-power-of-two interval. The 256 KiB SP tail is explicit.

## Work and observations

Each R1 panel has 56 or 72 tiles of 1,032 B. PI streams to a distinct buffer, SP DMA reads into two 1,032 B DMEM slots and the CPU reads 128 B uncached at a time between hardware samples. One outstanding SP DMA keeps the consumer refill protocol explicit. RSP compute is absent. CPU reads check a full checksum. Only the final two SP slot payloads, the unused DMEM suffix, submitted lengths and completion statuses survive inspection. PI CRC covers every byte, with guards on both sides. The long PI arm uses short matched consumers and crosses an active-page band.

SP and CPU sit in band 2 on selector 2. Move PI from band 2 to 3, 4, or 6 (selector 2, 2, 4, 6 respectively). The two Pak selectors can be coupled. This is a one-channel placement test. The first observed completion includes polling lag. Sequential busy reads can straddle a transition. Timed windows exclude setup, checks, logs and profile changes. The guest logs the initial idle PI status after boot and file access. If a sticky error was already present it clears PI once while idle, before timing, then checks again. Any error after that fails the run. Failure to drain or restore parks the guest without unsafe USB traffic. Other validation failures report terminal failure. No console actions here.

## Build and verify

On the Mac Pro with the project N64 toolchain, `make all` does a fresh full build for the selected profile. `make all T64_DMA_SMOKE=1` selects nine functional cases. Use `../aggressive_core_probe/run_ares.py` with `--protocol panel`. Run `python3 verify.py LOG --rom ROM` (add `--smoke` only for smoke). The transcript must have a matching ROM_SHA256 header. `python3 -B test_panel.py` exercises host invariants.

`PANEL,R` fields follow in order. Index, trial, mask (PI=1, SP=2, CPU=4), PI destination hex, proposed PI size, per-consumer size, elapsed Count, observed PI end, observed SP end, CPU end, SP submissions, SP bytes, CPU words, SP submissions sampling PI busy, CPU bursts sampling both busy, PI CRC, CPU sum, boot, phase, restored, SP status, success. CRC through SP status are hex. Inactive engines have zero measured work. Trial order rotates and reverses. Full mode requires 61 cases × 5 trials. Smoke and emulator data are excluded from all physical analysis.
