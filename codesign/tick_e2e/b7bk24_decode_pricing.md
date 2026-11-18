# b-7bk.24 step 1: codec pricing, bitpack-only vs pipelined RSP decode (Tick, no console)

**Scope correction (2026-11-18):** the 7.5–9.8k Q4 intercept was
measured for a window of **16 repeated 32-row commands**. It is neither a
per-stripe price nor 16 K-groups in one stripe. The former 921–997 ms
"stripe setup" rows misapplied a whole-window intercept to the
production GEMV body; they are withdrawn. See the source-bound
[command-window audit](b2lec_console_runbook.md#command-window-scope-correction-2026-11-18).
No global Tick calibration changed.

Source: b-2lec console ABBA (4acd65c7, `b2lec_console_runbook.md`): Q4 paired body 524 ticks/tile-group, serial decode +51,200 (LL) / +40,800 (Q3), 7.5–9.8k intercept of the 16-command window. Code: `analyze_path_2toks.py` (body now `PAIRED_BODY_TICKS=524`; 435 kept as `LEGACY_PAIRED_BODY_TICKS`, scenario `fast_paired_legacy435`), sweep `b7bk24_decode_sweep.py`. All rows: 5-cycle PI (slope 5/6), 2 tokens, cadence = steady ms/token.

## Table

[Full replay receipt](b7bk24_decode_pricing_receipt.json), regenerated after the
command-scope correction. This is a host Tick run, not console timing.

| option | ms/token | PI bytes/token | note |
|---|---|---|---|
| raw INT4, 524 body (reference) | 678.0 | 13,786,880 | legacy 435 body: 670.4 |
| (a) bitpack INT3, unpack +0 | 644.6 | 10,387,200 | floor; PI-bound shifts to RSP |
| (a) INT3, unpack +262 (0.5x body) | 781.6 | 10.39M | |
| (a) INT3, unpack +524 (1x body) | 918.5 | 10.39M | |
| (a) INT3, unpack +1048 (2x body) | 1204.9 | 10.39M | |
| (b) LL 2/3 + 524 body, serial decode as measured (+51,200) | 28,918.5 | 8,667,200 | 42x slower than raw INT4 |
| (b) LL decode 3x cheaper (17,066) | 10,043.8 | 8.67M | |
| (b) LL 10x cheaper (5,120) | 3,438.1 | 8.67M | |
| (b) LL 100x cheaper (512) | 903.0 | 8.67M | still worse than raw INT4 |
| (b) Q3 payload + decode as measured (+40,800) | 23,167.8 | 10,387,200 | |
| (b) Q3 3x / 10x / 100x cheaper (13,600 / 4,080 / 408) | 8,127.2 / 2,871.2 / 857.8 | 10.39M | |

Bitpack assumptions: INT3 rows are raw (no entropy), same 524 Q4 body plus an unpack add-on swept as a multiple of the body, because the console cannot separate nibble unpack from MAC inside the 524. Current sweep charges unpack and decode extra only per streamed RSP group, not resident GEMVs; the nonzero-unpack rows above supersede the earlier table. The next group’s PI transfer can overlap through the modeled ring; "pipelined" is therefore just a smaller decode extra, not a different structure.

## Break-even (decode ticks/tile-group at which compression equals raw INT4 678.0 ms/token)

- LL 2/3 entropy: 90 ticks/group (0.17x body). Measured 51,200 is 569x too high; 100x cheaper (512) still misses by 5.7x.
- Q3 entropy payload: 60 ticks/group (0.11x body). Measured 40,800 is 680x too high.
- Bitpack INT3 vs raw INT4: wins only if unpack add-on is <= ~63 ticks/group (12% of body); at 0.5x body it loses (782 vs 678).
- Reason: with RSP at 305 ms and PI at 590 ms (INT4), compression only shaves PI to 371-445 ms, so ~100-250 ms of RSP headroom is all decode can spend: ~60-90 ticks x ~(tile-groups/token).

## Recommendation

The codec does not stay in its measured form. Entropy decode must be ~570-680x cheaper than measured to merely tie raw INT4; no sweep point (even 100x) beats it, and the byte saving is only 37% (LL) / 25% (INT3) of PI traffic against a ~13% PI headroom. Keep raw INT4 as the plan of record (678 ms/token, ~1.5 tok/s, does not meet 2 tok/s; PI alone is 590 ms, so the next lever is PI rate/cache, not codec). INT3 bitpack is viable only if unpack is nearly free (<=63 ticks/group), which is unlikely without hardware unpack in the RSP kernel; it also costs quality (Q3). Drop the entropy decoder unless a prototype shows <~90 ticks/tile-group.

## Hardest unknown to prototype next

Real decode cost per tile-group of a pipelined (overlapped with PI/body, not serial) RSP-resident decoder or the INT3 unpack, within ~60-90 ticks. Second: trace actual in-situ command boundaries and distinguish submit, first
SP DMA, group body, last output DMA and retirement before replacing prices.
There is no supported additive per-stripe correction from the retained probe.
