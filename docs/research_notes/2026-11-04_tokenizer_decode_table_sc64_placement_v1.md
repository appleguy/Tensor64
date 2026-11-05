# Tokenizer decode table placement: SC64 cartridge SDRAM, not RDRAM (owner-directed record)

Date: 2026-11-04 · Scope: project record · Evidence: HOST / ANALYTIC (no console, no ROM build)

## Owner instruction

2026-11-03 16:39Z: "Document in the project and the tokenizer lab that the tokenizer decode table should be stored in SC64 to save RDRAM." This note is the project record. The tokenizer-lab record is `experiments/teacher_transfer_v1/tokenizer_lab_v1/SC64_DECODE_TABLE_PLACEMENT_20261104.md`; the slice anchor is `missions/n64-runtime/slices/03-bit-exact-deployment/SPEC.md` (Findings).

## What the decode table is

`experiments/teacher_transfer_v1/tokenizer_lab_v1/decoder_rom.py` (independent verifier `verify_decoder_rom.py`) generates big-endian student-ID-to-raw-byte decoder tables: 28 B header + 65,540 B (0xFFA4) u32 offset index over 16,384 IDs + packed raw vocabulary. Nine tables generated on WRX (2026-11-02 run01) total 163,824-169,634 B each (raw vocab 98,256-104,066 B; average raw token 6.1-6.35 B, p99 14 B). Safe aggregate SHA-256 `49eb896cd63205ee531e59895c0db6dcb5ac9485d885003bef0cf2a3b6ad5906`; independent audit `381bbf7299d7594f0dd600f13e9f39973a7349a57b5255a903c2ecbbbdf42f93`; private binaries under `F:\Tensor64\teacher_candidates\t64-ascii16k-decoder-rom-20261102-run01`.

The tables are currently a decoder-only research prototype: no BPE input encoder, no N64 binary linking, no physical throughput (lab README/RESULTS; `ON_DEVICE_TOKENIZER_ABI.md`). This placement record does not change that; it fixes where the table lives once it is linked.

## Placement decision

When the selected student's decoder table is linked into a real N64 deployment, it is placed in the cartridge ROM window - served from SC64's 64 MiB SDRAM - and not in any RDRAM section:

1. **RDRAM saved.** One table is about 166-170 KB, roughly 2% of the 8 MiB RDRAM budget. The fit tiers are tight: strict 7,597,480 B (SOL5 measured high-water), owner-approved stretch 8,357,228 B, hard ceiling 8,388,608 B, and the 128-context candidate already exceeds the strict tier by 20,976 B. Moving roughly 167 KB out of RDRAM is worth tens of KB of margin.
2. **Access pattern fits the cartridge path.** The table is read-only after build and is consulted once per generated token by ID: an 8 B offset-pair fetch plus about 6-14 raw bytes. The champion-shaped schedule already keeps PI busy with about 14.8 MB/token of weight streaming; adding roughly 10-20 B/token of decode reads is negligible bus traffic, and the per-token decode latency is hideable inside the pipelined schedule.
3. **SC64 serves the ROM window from SDRAM at PI speed.** Normal ROM reads are served from SC64's 64 MiB SDRAM (SD is not the per-DMA source for ordinary reads; `docs/research/SC64_PHYSICAL_BENCHMARKING_RESEARCH_2026-10-04.md`, DOCUMENTED). "Stored in SC64" therefore means: the table occupies ROM-image capacity (within the 66,977,792 B effective-ROM-plus-save-envelope cap) and is read over the same PI path as the other ROM assets - no RDRAM residency and no dedicated staging buffer required.
4. **The ABI already requires the account.** `ON_DEVICE_TOKENIZER_ABI.md` mandates that the direct student ID-to-UTF8 decoder be memory/CPU accounted alongside the model; this decision fixes the ROM/SC64 side of that account.

## Consequences and non-consequences

- The deployment layout (SCO-303 `tensor64-deployment-layout-v1`) must inventory the decoder table in the ROM/SC64 section list and the ROM-image cap arithmetic, and must exclude it from the RDRAM high-water estimate.
- It adds about 167 KB to the ROM-image budget; cart fail-closed arithmetic must include it together with the save envelope.
- This is not an implementation: the table is still unlinked and no ROM has been built. Nothing changes in geometry, vocabulary, or encoder scope.

## Evidence pointers

- `experiments/teacher_transfer_v1/tokenizer_lab_v1/decoder_rom.py`, `verify_decoder_rom.py`, `N64_BE_DECODER_ROM_AGGREGATE.json`, `N64_BE_DECODER_ROM_INDEPENDENT.json`, lab README/RESULTS (decoder-table sections).
- `docs/research/SC64_PHYSICAL_BENCHMARKING_RESEARCH_2026-10-04.md` (SC64 SDRAM/PI behavior).
- `/Volumes/NVM/Paperclip/workspaces/tensor64/sco303_memory/REPORT.md` (fit tiers, cart cap).
