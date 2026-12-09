# Pebble-25M: TIL06 mixed 4/5-bit records — console 843.7 ms/token

Seat `tensor64-lead` lane `pebble25`, 2026-12-09. **Evidence class: PHYSICAL**
(console), with Ares and host gates noted where they apply.

## Result

The mixed 4/5-bit TIL06 pack runs on the console at **843.726 ms/token**
(repeat 843.704), against 880.426 for the uniform W5 GPTQ ROM `789c88f1`:
**−36.7 ms/token (−4.2 %)**, 160/160 tokens, budget=ok, zero crashes, zero
`PEBBLE_FAIL` rows.

- ROM `til06j` sha256 `508c8f6e9698b7c58087ca4dc4b9d075e3660ed7e8cf9bfaa0061d2910f59ef6`
  (TIL06 guest build, `PEBBLE_EMU_LOG=0`, 14,893,056 B).
- Pack `mix45safe.til06full.t64p` sha256
  `8b15367d5549a1a94da73f07b8f88609a80ac7325456f1fbfc951eb83cf649ea`
  (14,446,464 B; code 13,414,656 B; header flags 224).
- Two console runs produce identical token streams (all five prompt texts
  byte-identical), so the ROM is deterministic.
- The Ares twin `til06i` (sha256 `4197a5dd…`) produced the **same five prompt
  texts** at 887.991 ms/token. Ares absolute timing is not the console gate;
  the console number is the one that counts.

## Ledger per token (160-token averages)

| counter | W5 TIL05 `789c88f1` | TIL06 mixed `til06j` | delta |
|---|---:|---:|---:|
| ms | 880.439 | **843.726** | **−36.713** |
| PI bytes | 15,394,982 | 13,422,720 | −1,972,262 |
| PI busy hi | 721.770 | 635.987 | −85.783 |
| PI busy lo | 648.597 | 571.605 | −76.992 |
| RSP busy (TL total) | 589.675 | 532.220 | −57.455 |
| recomb inside RSP | 392.210 | 399.061 | +6.851 |
| wait (exposed RSP) | 106.346 | 48.982 | −57.364 |
| recomb_ms | 426.112 | 432.620 | +6.508 |
| scan_ms | 388.083 | 388.949 | +0.866 |
| stage_ms | 36.361 | 36.201 | −0.160 |
| submit_ms | 3.286 | 4.560 | +1.274 |
| pi_dma | 137.05 | 124.40 | −12.65 |

The byte cut (−12.8 %) removes 85.8 ms of PI busy; the exposed wait falls by
57.4 ms and the wall follows by 36.7 ms after the 4-bit unpack cost
(+6.5 ms recombine, +1.5 ms scan kernel, +1.3 ms submit). This is the first
byte lever that pays more than 1:1 against the CPU wall, because it pushes
the stream below the scan+recombine share instead of shaving an already
hidden part of it.

## Format and kernel

- TIL06 header flag bit 7. Per-tensor widths from the pack table: 5-bit
  tensors keep the TIL05 320 B record (40 planes, `u = code + 16`); 4-bit
  tensors are 256 B (32 planes, byte p holds `lo = u(col p)` and
  `hi = u(col p+32)`, `u = code + 8`).
- Every group is a full-width record, including the last group of a short
  tensor (zero-code columns, cancelled by the zero point). This costs
  +448,768 B of stream (~4 ms) and removes the tail RSP bodies (~1.3 KB
  IMEM), so the TIL06 overlay has only full-width entries.
- Scales are copied verbatim into one contiguous region after all code
  streams (the TIL05 rule; interleaved scales fail model init at `pre_sc`).
- RSP overlay: shared full/tail body, pitch in `s2`, entry in `t9`; command
  ids 4/5/6/7 are the 4-bit full/tail/2D/tail2D stubs. The 4-bit kernel
  algebra is `clo = 256·x_p`, `chi = 16·x_{p+32} − 256·x_p` on the
  `0xF0`-masked byte, zero point via `v28.e7 = 8`, preserving the 5-bit
  2^16 product invariant.
- Quality gate (HOST): GPTQ mixed KL 0.148266 / argmax 162 of 192, worst
  violation margin 0.5491728782653809 = the W5 tau*, so the policy passes
  the same owner margin gate as the shipping W5 pack
  (`2026-12-09_pebble25_mixed45_quality_and_rtn_gap.md`).
- Host gates (HOST): all-5 TIL06 ref == float oracle 160/160; mixed TIL06
  ref == mixed row-pack CPU 160/160.

## The guest 4-bit crash and its root cause

Mixed TIL06 guest builds crashed at the first prefill matvec with no token;
the all-5 TIL06 twin ran. The stock crash screen died in `display_init`
before printing, so the handler was redirected to a USB dump and the ring
was shrunk (`PEBBLE_CRASH_RESERVE=900000`) to let `console_init()` survive.
The dump gave RSP PC `0x0bdc`, halted, and `fp=0x8e0`.

`0x8e0 = 0x420 − 320 + 6·256`: `fp` was computed with the 5-bit pitch (320)
while `s2` held the 4-bit pitch (256), so the cover loop stepped
`0x420…0x920` and never matched `fp`. The assembled blob showed why:

```
li fp,0x420; subu fp,fp,s2; addu fp,fp,t0   ← TIL06 branch (correct, 0x920)
li fp,0x2e0; addu fp,fp,t0                  ← W5 fallthrough clobbers it
```

The final `li fp, PB3_BLK − PB3_STAGE_REC / addu fp, fp, t0` sat outside the
`#if/#elif/#else` and ran for TIL06 too. With the all-5 pack `s2` is 320, so
both formulas coincide, which is why only the mixed build failed. Fix: each
branch now computes its own `fp` (`PB3_BLK − s2 + k0·pitch` under TIL06).

## Rebuild recipe (mac.local)

```
make -B BUILD_DIR=obj_t6j PEBBLE_GEN=32 PEBBLE_SAMPLING=1 \
  PEBBLE_BUDGET_SECONDS=1800 PEBBLE_RSP_SCAN=3 PEBBLE_TIMELINE=1 \
  PEBBLE_EXACT_FIT=1 PEBBLE_SCALES_RESIDENT=1 PEBBLE_D2=1 \
  PEBBLE_D2_MASK=0x17F7FD PEBBLE_CTX_FIT=1 PEBBLE_W5=1 PEBBLE_TIL06=1 \
  PEBBLE_PIPE_DEPTH=2 PEBBLE_RECOMB_NATIVE=1 PEBBLE_EMU_LOG=0 \
  PEBBLE_PACK=~/T64-build/packs-sr/mix45safe.til06full.t64p \
  ROM_BUILD_ID=til06j N64_INST=~/.local/share/n64-toolchain
python3 scripts/run_pebble_demo_physical.py \
  --build benchmarks/n64/pebble25_demo --output evidence/<ts>-til06mixed \
  --expected-sha 508c8f6e…
```

The pack is built from the exact-width row pack with
`scripts/pebble_til06_pack.py --src mix45safe.gptq.t64p --out mix45safe.til06full.t64p`.

## Evidence

- Console runs: `mac.local:~/T64-build/scan32-v4/evidence/20261209T163753Z-til06mixed/`
  and `…20261209T164124Z-til06mixed-r2/` (guest USB logs, receipts).
- Ares twin: `mac.local:~/T64-build/t6-gate/til06i/` (guest.log, 160 tokens).
- W5 baseline: `~/T64-build/scan32-v4/evidence/20261209T050339Z-w5gptq/`.
- Pack: `mac.local:~/T64-build/packs-sr/mix45safe.til06full.t64p`.

## CPU floor (recomb-skip twin)

`til06k` (same recipe + `PEBBLE_RECOMB_SKIP=1`, sha `0f854d60…`) drops the
integer recombine to measure the CPU floor. Compared on the same first 82
tokens (the garbage-logit run hits EOS early, as the W5 skip twin did):

| first 82 tokens | til06j | til06k skip |
|---|---:|---:|
| ms | 843.328 | **733.077** |
| cpu_ms | 806.363 | 450.593 |
| rsp wait (rsp_ms row) | 36.733 | 281.815 |
| PI busy hi | 635.767 | 624.321 |
| scan_ms | 292.186 | 291.410 |

Removing ~356 ms of CPU recombine buys only 110 ms of wall: the exposed RSP
drain rises by 245 ms and becomes the wall. So the recombine cannot simply
be deleted; the next lever is either cheaper recombine or fewer/cheaper RSP
drains, not another code-byte cut alone. Evidence: `…164811Z-til06skip/`.

## Next

- Cheaper recombine or fewer RSP drains, given the 733 ms skip floor above.
- The TIL06 byte cut now reaches the wall (−36.7 ms for −1.97 MB/token,
  ~18.6 ms/MB at the margin). The remaining wall is scan+recombine
  (821 ms of 844); further byte cuts stay useful only while PI busy
  (636 ms) is above that share.
