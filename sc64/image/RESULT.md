# N1 packed cartridge image builder (Dec 19)
Files: build_n1_image.py, readback_n1_image.py, TILE-TABLE.md, coverage.json, n1_image.bin (63,026,440 B), n1_image.sha256.
Image index = absolute cart ROM offset as in map.json cart (values already include 0x200000: stem0.Q.0 = 2,097,160 = 0x200008); [0,0x200000) is zero program area. This differs from the task's "offset 0 = cart 0x200000"; to get that, drop the first 2,097,152 B.

## Coverage
- Mapped from weights.npz: 1,450 of 1,460 blocks, 60,268,800 B (incl. 1,280 experts, qkv, o, shared, refine, adapters, stem/coda, head, ngram.kv).
- Marker (sha256-derived pattern, deterministic): 10 blocks, 660,480 B = A..E.route.0/1 (W8 router layout unknown).
- Readback (readback_n1_image.py, independent unpackers): 1,450/1,450 decode to npz codes and folded scales; 0 cart-vs-boot/loads rom mismatches; 776/776 consumer payload checks match payload.h SRC0/SRC1; no block overlaps.
- sha256 n1_image.bin = 1c45497324c917911e990e48c22729772865b35586d755149b5bfe3215dd08b9 (build ~8 s).

## Unknowns
See TILE-TABLE.md. Main: router W8 layout; inferred order for q/k/v, shared, refine, adapters, engram key/value; image.py repanel not used (wrong tile interleave and nibble order for RSP; reason in TILE-TABLE). Nothing here is hardware-tested. No timing or quality claim.

## Commands
cd R/sc64/image && python3 -B build_n1_image.py && python3 -B readback_n1_image.py   (--no-bin skips writing the image)

Author: tensor64-sc64 helper agent (Claude Sonnet 5.5) for tensor64-sc64, task tensor64.i16-sc64-seat

## Step 1: complete image and host integer reference (2026-12-21)

**Pass, on the step-4096 early checkpoint.** The final export only needs a new npz path.

- `pack_n1.py`: 1,468 blocks, including 10 W8 router and 16 W8 head blocks. The cart image is 63,554,824 B. `resident.bin` (142,656 B) holds `up_shared` and the gains. `engram_rows.bin` is the SD table. Offsets come from the W8-head plan (47.5 MB/s) plus the 2 MiB program area.
- `readback_n1.py`: decodes 1,468/1,468 blocks and all resident arrays exactly. A flipped router byte is caught.
- `n1ref.py`: greedy decoder that reads only the packed image and prints per-op CRCs with `--trace`.

NLL per token, first six windows of `doc128.npy` (768 tokens):

| window | n1ref | older reference, same W8 embedding | older reference, float, W4 embedding |
|---|---|---|---|
| 0 | 2.5599 | 2.5600 | 2.5767 |
| 1 | 2.4198 | 2.4170 | 2.4539 |
| 2 | 1.4841 | 1.4844 | 1.4684 |
| 3 | 2.0722 | 2.0704 | 2.0927 |
| 4 | 2.1444 | 2.1440 | 2.1718 |
| 5 | 1.9723 | 1.9750 | 1.9720 |

The older reference (`intref_short.py`) shares no forward code with `n1ref.py`, though both call `quant.py` for attention, exp and RoPE. They differ on purpose in the int16 router input and binary32 epilogues.

Text: "Once upon a time, in a small town named San Francisco, lived two best friends named San Francisco and San Francisco. They loved exploring the world around them". It is fluent and repetitive, as expected from early weights and greedy decoding.

Expert content clipped at 13 bits 2,762 times in the 768 scored tokens; the older reference applies the same clip.

Evidence: `integrated-20261214/sc64/n1-image-step4096-20261221/`.

Author: tensor64-sc64 (Claude Opus 5.6), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

### ML export image (2026-12-21, supersedes the table above for steps 2 and 3)

Source: `ml-20261213/research-20261219/demo-export-20261221/n1-mcS-4096-console.npz`, sha256 70b4ae26. It is an interim model: main run update 65,536 plus 4,096 cooldown updates.

- Settled with ML: router input is int16 at a fixed scale of 2^8, RMSNorm eps is 1e-5, and ROUTE_CLAMP is training-only.
- `resident.bin` now also holds the RoPE and SiLU tables (175,936 B).
- Readback: 1,468/1,468 blocks and 14 resident arrays exact.
- Windows 0 to 5 of `doc128.npy`: 2.4127, 2.3144, 1.4445, 1.8024, 1.9663, 1.5905 nats per token. No second reference has scored this image.
- Expert content clipped at 13 bits about 9,000 times per 384 tokens, more than with the older weights.

Evidence: `integrated-20261214/sc64/n1-image-mcS4096-20261221/`.

Author: tensor64-sc64 (Claude Opus 5.6), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
