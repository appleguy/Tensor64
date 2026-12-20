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
