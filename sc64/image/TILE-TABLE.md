# N1 tile table (Dec 19)
Paths: R = codesign/l1-20261211/cycle-12b-20261212/integrated-20261214. Tile = 1,032 B: 1,024 B codes then 4 x u16BE scales (Q15 << shared exp; all exps are 0, max folded scale 4,414 < 65,535). Tile (rb,g) = rows 32rb..+31, cols 64g..+63; scales = npz scales[g, 4rb..4rb+3]. Block data = consecutive tiles, rb-major, group-minor ("stripe" = one rb, all groups). Evidence for stripe order: R/readiness-20261219/checks/down.py:214 `(stripe*18+g)*1032`, pair/gen_vec check pairk/gen_vec.py:29 `draw(2,8),draw(1,8),draw(16,1)`, R/sc64/ladder/skel/rsp_l1w4r.S:85-87,131 (one 1,032 B DMA per tile, groups ascending).

NOTE: image.py `repanel` (trainer-ref-l1/image.py:36-45) is NOT used: it emits group-major, all codes then all scales per panel and the quant.py pack_codes nibble order (CPU t64_mat). The RSP kernels read per-tile contiguous 1,032 B (rsp_l1w4r.S:87), so repanel output would be wrong for them.

Two nibble layouts (both bit-exact in the host RSP simulators):
- DENSE (rsp_l1w4r, all GEMV blocks): bytes [rowgrp4][pair32][row8]; lo nibble = even col, hi = odd col; value+8. Evidence R/readiness-20261219/checks/down.py:97-106; inverse at R/sc64/ladder/pairk/check.py:26-30.
- PAIR (expert pair kernel): bytes [half2][col64][row8]; lo = row r, hi = row r+8 within each 16-row half; value+8. Evidence R/sc64/ladder/pairk/newcheck.py:2-5, gen_vec.py:31. Re-checked Dec 19: pairk n64.bin and readiness/interface/pair/n64.bin both pass testpair(seed=1) with this packer.

| block class | npz tensors (prefix core.L. = layer A..E -> L=0..4) | slice | tiles | order / layout | evidence | status |
|---|---|---|---|---|---|---|
| L.expertK (256/layer) | core.L.{gate,up,down}.{codes,scales,exp}[K] | gate 64x512, up 32x512, down 512x64 | 16+8+16=40 | gate(2 stripes x 8 g), up(1x8), down(16 stripes x 1 g); PAIR | problem.py:145, gen_vec.py:29-31 | MAPPED |
| x#a/x#b | none (runtime copies of L.expertK by routed id) | - | 40 | not a cart block; m19 README item 2 | map.json README | n/a |
| L.qkv.0-3 | core.L.attention.{q,k,v}.weight | q 512x512, k 256x512, v 256x512 concatenated q,k,v; block n = tiles 64n..64n+63 | 64 each (256 total) | DENSE | problem.py:131 (4 recs/layer); split order q,k,v INFERRED from op order | MAPPED, order INFERRED |
| L.o.0-1 | core.L.attention.o.weight | 512x512, block n = tiles 64n.. | 64 | DENSE | problem.py:132 | MAPPED |
| L.route.0-1 | core.L.router.weight.{codes(256x512 int8),scales fp16(256)} | - | 64 each | W8 row layout in 2x66,048 B | problem.py:127 | UNKNOWN (marker); no W8 RSP/CPU layout found for 256 rows; gen_route.py handles 30 rows only |
| L.shared | core.L.shared.{gate,up,down}.weight | 128x512, 128x512, 512x128 | 32+32+32=96 | DENSE in that order | problem.py:136 | MAPPED, order INFERRED |
| refine | wide.{gate,up,down}.weight | same shapes | 96 | DENSE gate,up,down | problem.py:134 | MAPPED, order INFERRED |
| Lp.adapter (p=2,3) | core.L.adapters.(p-2).{0,1}.weight | 0: 64x512 (16 tiles), 1: 512x64 (16 tiles) | 32 | DENSE, 0 then 1 | problem.py:137 | MAPPED, order/index INFERRED |
| stemN.{Q,K,V,O}.n | dense.N.attention.{q,k,v,o}.weight (N=0,1) | 4 stripes per block (Q,O: 512 rows; K,V: 256 rows) | 32 | DENSE; block n = tiles 32n.. | problem.py:107-110 | MAPPED |
| stemN.{G,U}.n | dense.N.ffn.{gate,up}.weight 1152x512 | 4 stripes per block, 9 blocks | 32 | DENSE | problem.py:111 | MAPPED |
| stemN.D.n | dense.N.ffn.down.weight 512x1152 | 2 stripes x 18 groups per block, 8 blocks | 36 | DENSE; stripe*18+g | down.py:214, down README line 3 | MAPPED |
| coda.* | dense.2.* (same as stem) | same | 32/36 | DENSE | problem.py:107 g[2]='coda' | MAPPED |
| head.n (8) | embedding.weight (tied; 2048x512, scales 8x256) | 8 stripes per block | 64 | DENSE | problem.py:~150 gemv('head',512,..64) | MAPPED, tied-embedding use INFERRED |
| ngram.kv.0-1 | engram.key.weight, engram.value.weight (512x256 each) | block 0 = key, block 1 = value | 64 each | DENSE | problem.py gemv('ngram.kv',..,64) | MAPPED, key/value order INFERRED |

Not in cart (no block): core.L.up_shared (32x512), engram.rows (512 MiB, SD), gains/route_offset/ema floats, routers (see UNKNOWN). Lead-in: the 8 B before each record are the last 8 B of the previous record in a contiguous run; at 0x200000 they are program area (zero). Padding between experts is zero.
UNKNOWN list: (1) W8 router layout (10 blocks); (2) q/k/v, shared, refine, adapter and engram.key/value internal order are inferred from op order and sizes, not kernel-verified; (3) whether npz layer A..E = core.0..4 and stem0/stem1/coda = dense.0/1/2 (name order from problem.py:107; npz has dense.0-2 and core.0-4 only).
