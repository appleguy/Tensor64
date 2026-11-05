# Decode table placement record - SC64 (owner-directed, 2026-11-03 16:39Z)

Owner instruction: "Document in the project and the tokenizer lab that the tokenizer decode table should be stored in SC64 to save RDRAM." This file is the lab-side record; the project record is `docs/research_notes/2026-11-04_tokenizer_decode_table_sc64_placement_v1.md`, and the slice anchor is `missions/n64-runtime/slices/03-bit-exact-deployment/SPEC.md` (Findings).

## Lab facts this record binds to

- The nine big-endian decoder tables (WRX run01, 2026-11-02) are 163,824-169,634 B each: 28 B header + 65,540 B (0xFFA4) u32 big-endian offset index (16,385 entries) + packed raw vocabulary (98,256-104,066 B).
- Safe aggregate SHA-256 `49eb896cd63205ee531e59895c0db6dcb5ac9485d885003bef0cf2a3b6ad5906`; independent audit `381bbf7299d7594f0dd600f13e9f39973a7349a57b5255a903c2ecbbbdf42f93`; private binary directory `F:\Tensor64\teacher_candidates\t64-ascii16k-decoder-rom-20261102-run01`.
- Decoder only: no input tokenizer encoder, no BPE merge algorithm, no student head weights, not linked into any N64 binary, no physical throughput claim.

## Placement rule for this lab's artifacts

When the selected student's decoder table is linked into a real N64 binary, it is placed in the cartridge ROM window (SC64 64 MiB SDRAM-backed) and not in RDRAM:

- Saves about 166-170 KB of RDRAM (roughly 2% of 8 MiB) against the fit tiers strict 7,597,480 B / owner-approved stretch 8,357,228 B / hard ceiling 8,388,608 B.
- Per-token access (8 B offset pair + about 6-14 raw bytes) is negligible against the about 14.8 MB/token PI weight stream; ordinary ROM-window reads are served from SC64 SDRAM at PI speed.
- Adds about 167 KB to the ROM-image budget (cap: effective ROM plus save envelope <= 66,977,792 B).

This changes nothing in encoder scope, vocabulary, or the ABI hard rules; `ON_DEVICE_TOKENIZER_ABI.md` remains the ABI authority and the tables remain decoder-only research prototypes until a real N64 binary links them.
