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

## Physical capture

Use the locked Mac Pro controller in `scripts/run_l1_panel_physical.py` from a pinned stage. The positional arguments are ROM, its SHA-256 and a fresh output directory. `--offline` checks local pins and holds without device traffic. Run only with console custody and the known demo image idle. Boot and timing evidence are separate. The controller captures the installed firmware, checks every byte against the rollback image with the unused FPGA pages zero-filled, verifies the exact guest ROM in cart SDRAM after execution, then restores and reads back the demo even on verification errors. The SC64 backup command uses cart SDRAM. Do not run it outside a restore-capable session. No gateware writes are performed.

A physical result requires a passed receipt, raw guest transcript with its matching session marker and ROM SHA, checked hashes for prior/panel/restore and the independent full readback, plus a successful repeat of `verify.check`. CLI `verify.py` alone labels emulator evidence only. The raw CPU workload issues uncached reads. Its wall time cannot price cache-resident computation. SP covers the CPU-driven DMA queue with a halted RSP, not simultaneous vector instructions. See the current physical run ledger for measurements and limitations.

### L1 cache placement panel

Build with §make all T64_CACHE_PANEL=1§ on the Mac Pro. The v3 ROM keeps the
same PI and SP controls. For each CPU condition it runs KSEG0 and KSEG1 reads
against both a 4 KiB repeating window and a linear region. Every case sums the
same ordered 32-bit values in 32-word chunks with the same polling loop. Both
56- and 72-tile lengths end in 16 words. The first 4 KiB are touched once
through KSEG0 before timing. A cached address alone does not guarantee residency.
PI is an independent producer. CPU and SP touch their own buffers.

Use §run_ares.py --protocol cache§ to validate data and completion before
sending the same full image to the locked console runner. The verifier checks
16 smoke rows or 785 full rows. It also accepts archived v2 traces.
Only console measurements qualify timing. CP0 completion stamps include the
delay until the driver observes a completion. This experiment excludes cache
preparation, activation math, dequantization and useful RSP arithmetic.
