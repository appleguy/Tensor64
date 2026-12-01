# Pebble-25M RSP tile GEMV v2: lane = row, 4.9× fewer predicted cycles, bit-exact

**Date:** 2026-12-01
**Evidence class:** SIM-PIPE-UNVALIDATED for cycles (in-order issue model
`codesign/event_sim/rsp_pipe.py`; no console, no Ares timing). HOST for
correctness: a text interpreter and the T-22 word decoder executing the
assembled binary, both against the fixed-point contract.
**Files:** `benchmarks/n64/rsp/pebble_tile_gemv_v2.S` (generated),
`scripts/pebble_gemv_v2.py` (layout, coefficient table, scheduler, generator,
interpreter, pack check, T64TIL03 repacker), `scripts/pebble_gemv_v2_binxcheck.py`
(binary cross-check), `scripts/predict_pebble_rsp_gemv.py --kernel v2`.
The v1 kernel `pebble_tile_gemv.S` is unchanged.

## 1. Result

Same policy pack as the v1 report (SHA `1ddf4211…`, tiles `1806bb46…`), same
issue model, same scaling rule (per-iteration cost × exact count).

| width | v1 cyc/row | v2 cyc/row | v2 cyc/block | v2 VU/SU per block | v1 cycles | v2 cycles |
|---|---:|---:|---:|---:|---:|---:|
| 4-bit | 76.875 | 14.609 | 116.875 | 104 / 111 | 467,400 | 88,825 |
| 5-bit | 101.875 | 21.109 | 168.875 | 160 / 119 | 16,885,781 | 3,504,156 |
| 6-bit | 100.875 | 20.109 | 160.875 | 152 / 127 | 22,582,886 | 4,502,891 |
| **total** | | | | | **39,936,068** | **8,095,872** |

- **−79.7 %** cycles (4.93×); 0.3197 cycles/code; **0.1295 s/token** at
  62.5 MHz (v1: 0.639 s), 82.98 % headroom against the 47,579,207 budget.
- v2 cycles count 49,500 blocks (60 short blocks counted as full, see §4).
- Residual per block: VU-bound 5/6-bit loops run 8–9 cycles above the VU
  count (1 vector RAW stall, taken-branch bubble, single-issue delay slot,
  ~5 SU-only cycles at iteration start while the first LPVs land).
- Coefficient prologue (not in the loop count): 320 (tensor, group) pairs ×
  ~100 cycles ≈ 32 k cycles/token (0.4 % of v2) — estimate, not generated.

Reproduce: `python3 scripts/predict_pebble_rsp_gemv.py --kernel v2 --pack pack.policy.t64p`.

## 2. v1 is not executable RSP code (found while doing this)

Assembling `pebble_tile_gemv.S` with the libdragon `rsp.inc` flow
(mips64-elf-gcc 16.2, `-march=mips1`) fails, and the arithmetic would be wrong
even if it assembled:

1. `mult`/`mfhi`/`mflo` — "not supported by RSP" (the RSP SU has no multiplier).
2. `vsrl`/`vsll` are not instructions; rsp.inc macros expand them to
   VMUDN/VMUDL/VMUDM, which **overwrite the accumulator**, and v1 places them
   between its VMADM chains; they also need `setup_vsll` and only shift 1–7
   (`vsrl8` for 8–15).
3. `vmudm/vmadm` take `vt` unsigned and return ACC bits 16..31; with small
   code×x products `vsar ACC_MD` returns ~0 (and negative x are read as
   65536+x). The exact lane dot needs VMUDH/VMADH (product << 16) or VMUDN.
4. T64TIL02 rows are 34/42/50 B, so rows 1..7 of a block are not 16-B aligned
   and `lqv` loads only up to the 16-B boundary.
5. 5-bit: one `llv` loads 4 bytes (lanes 0–1) but the unpack reads 8 lanes.
6. `bne t9, 8, …` is an assembler macro (extra `li at`).

So the v1 cycle count (39.9 M) is an issue-model count of a listing, not of a
working kernel. Anyone wiring v1 into an RSPQ overlay or Ares test will hit (1)
and (2) at assembly time.

## 3. What v2 does

**Lane = row.** One iteration consumes one 8-row × 64-column block. Vector lane
r is output row r for the whole block, so the dot never needs a horizontal sum
and the per-row scale is applied in the vector unit.

**Layout T64TIL03 (byte-planar).** Per block: B byte planes (B = 32/40/48 for
4/5/6 bits), plane b = byte b of rows 0..7, then the eight FP16 scales (16 B).
Block bytes 272/336/400 equal T64TIL02's 8×34/42/50. One `lpv` loads a plane
with lane r = byte << 8 (bits 8..15). Field map (u = code + bias, unsigned):

| width | byte b, bits 8.. | bits ..15 |
|---|---|---|
| 4 | u[b] (8..11) | u[32+b] (12..15) |
| 5 | u[b] (8..12) | b<24: bits 2..4 of u[40+b] (13..15); b≥24, i=b−24: bit i>>3 of u[56+(i&7)] (13), bits 0..1 of u[40+i] (14..15) |
| 6 | u[b] (8..13) | bits 2q..2q+1 of u[48+(b&15)], q=b>>4 (14..15) |

**Exact masked multiply-accumulate.** A field holding bits j.. of u[c] at lane
bit p contributes (field << p)·X with X = x[c]·2^(16+j−p) = u-bits·x·2^16.
Each byte's top field is MAC'd unmasked (`vmadn`, X_top) and each other field
masked (`vand`) with X_f − X_top; the products of one byte sum to an exact
multiple of 2^16. No shifts at all: 2·fields − 1 VU ops per byte (3 for 4/6-bit
bytes, 3 or 5 for 5-bit bytes). Coefficients are per (column) and broadcast to
all lanes with `e(k)`; the mapping keeps them in natural lane order, so the
prologue builds them with per-vector shifts/subtracts of the 64 x values (12
vectors + masks/bias + −Σx = 224 B per group).

**ACC discipline.** VAND/VADDC/VADD overwrite ACC_LO. Because every byte's
product group sums to a multiple of 2^16, garbage in ACC_LO between groups never
reaches ACC_MD; the generator keeps each byte's MACs contiguous (no logical op
inside a group). `vmudh` preloads −bias·Σx·2^16. Then `vsar ACC_MD` = signed dot.

**Scale in the VU.** SU per row: `lhu`, `srl`, `andi`, `ori`, `addiu −14`,
`sllv` → M' = (1024+m) << (e−14), `mtc2` low half to `$v30[r]`, `srl 16`,
`mtc2` to `$v31[r]`. VU: `vmudm D,$v30` + `vmadh D,$v31` → ACC = dot·M';
`vsar MD/HI` = (dot·(1024+m)) >> (30−e) = (dot·scale_q15) >> 20 exactly (the v1
contract). Output int32 is kept as split planes per block ([lo×8][hi×8]) and
accumulated with `vaddc`/`vadd` one iteration later (software pipelined).

**Scheduling.** `pebble_gemv_v2.py gen` list-schedules SU against a fixed VU
order (masks two bytes ahead, LPV four bytes ahead), pairs SU/VU per the issue
model (load→store rule included), and linear-scan allocates $v00–$v15 (MAC
results go to dead registers, so $v00 is not reserved). Loop-carried: masks and
planes of bytes 0–1 of the next block, and the previous block's result.

## 4. Contract and layout changes (explicit)

- x[c] ∈ [−16, 16] (unchanged); FP16 scale sign 0 and exponent **14..30**
  (v1 allowed ≥ 10; the policy pack has 16..25 and the GPTQ base pack 15..25,
  every row checked).
- |dot| ≤ 32767 per row and group. The only violation inside the x contract is
  a 6-bit row whose 64 codes are all −32 with all x = −16 (dot = +32768); the
  pack has **0** such rows (checked over every 6-bit row). 5-bit max is 16384.
- |output| < 2^31 (VADD saturates rather than wraps).
- **T64TIL03 bytes: 18,374,720 B** quantized (+13,000 B, +0.071 % vs
  T64TIL02's 18,361,720). The extra bytes are the 60 short last blocks
  (in_proj, 2707 rows = 338·8+3, 10 groups × 6 tensors) padded to 8 rows with
  zero codes and scale 0x3800. Without the short blocks the byte count is
  identical. Container: same header/table as T64TIL02, magic `T64TIL03`, file
  18,614,528 B, SHA `c28011cd…` (`pebble_gemv_v2.py pack`).
- Output layout: split lo/hi int32 planes per 8-row block (32 B); one final
  pass (or the CPU) interleaves. DMEM: 32 B scratch must precede the first
  output block.
- IMEM: all three loops with entries/drains assemble to 3,488 B of 4,096 B;
  an RSPQ overlay may need to carry fewer widths per overlay.

## 5. Validation

| check | scope | result |
|---|---|---|
| `host_tilecheck` (canonical vs T64TIL02 decoders) | 68 tensors, 24,428,224 values | mismatches 0, ok=1 |
| `pebble_gemv_v2.py check` (text interpreter, RSP semantics of `machine.py`) | **all 49,500 policy-pack blocks** (incl. 60 short) + 53 synthetic edge blocks; x random / all +16 / all −16 / alternating | 396,424 rows, **0 mismatches**; TIL03 round trip exact |
| `pebble_gemv_v2_binxcheck.py` (assembled words → T-22 `machine.py` + LPV/SLLV) | 900 runs, 25,190 rows, 1–6 blocks per run | **0 mismatches** |
| same check on the GPTQ base pack (tiles `b224bcc8…`) | all 49,500 blocks + edges | 396,424 rows, **0 mismatches**; scale exponents 15..25; 0 all −32 6-bit rows |

The reference is the v1 report's fixed-point contract:
`out = Σ_groups (dot·scale_q15) >> 20`, `dot = Σ (u−bias)·x`, 64-bit host ints.
The one excluded synthetic case is the §4 6-bit corner, kept as a test of the
precondition boundary. Both interpreters are HOST evidence; the RSP semantics
come from `codesign/rsp_superopt/verify/machine.py` (T-22, Ares-checked for its
op subset); LPV (byte << 8, 8-B aligned) is added from the RSP manual and is
the one op not previously checked against Ares — the paired GEMV prototype
(T-23) used LPV on Ares, but this kernel has not run in Ares.

## 6. Tried and rejected

- **Software-pipelined/unrolled v1 row loops (SU/VU interleave across rows):**
  v1 is SU-heavy (8 `mfc2` + 7 `addu` + scale per row); pipelining could at
  best approach max(VU 47, SU 42) ≈ 50 cycles/row, still 2.4× v2, and v1's
  arithmetic is invalid (§2). Abandoned for lane = row.
- **Unroll ×2/×4:** not needed — v2 is within 5–6 % of the VU bound per block,
  and IMEM (3,488 B already) does not allow it.
- **16-bit lanes (`lqv` words) for whole codes:** with |x| ≤ 16, VMADN needs
  field position − bit ≥ 6 and VMADH position ≤ bit (for ACC scale 2^k the
  windows are p−j ∈ [k−26, k−16] ∪ [k−10, k], a gap of five values), so for
  5-bit codes (bit 0..4) position k−11 of every 16-bit word is unreachable
  for any k, and nibbles at position 4 overflow. 6-bit via `lqv` costs 160
  VU/block vs 144 with byte planes.
- **Vector shifts (`vsrl` macros) for the high plane:** clobber ACC; replaced
  by in-place masks with pre-shifted coefficients.
- **FP16→Q15 in the VU per block:** needs a per-lane variable shift (no RSP
  op); ~15 VU ops/block vs 9 SU ops/row in the otherwise idle SU. Rejected.
- **Bias folded into the epilogue:** needs dot_u (up to 64,512) in 16 bits.
  Rejected; one VMUDH preload per block instead.
- **Isolated masks for every field:** exact and order-free but 1 more VU op per
  byte (5-bit 192, 6-bit 192 VU/block). Kept only as the fallback design.
- **Keeping 18,361,720 B exactly:** possible only if the 60 short blocks are
  left in T64TIL02 form for a CPU fallback; chosen padding (+13,000 B) instead.
- **Superoptimizer (`rsp_superopt/search`):** not run. Its search space is
  permutations of one fixed listing proved by T-22 tiles for the
  `rsp_scaled_i4` kernel; v2 is a different algorithm with its own scheduler,
  and the remaining gap to the VU bound is ~5 %. Its verifier engine was not
  needed; the T-22 `machine.py` interpreter was reused read-only from the repo.

## 7. GPTQ pack

Run on mac.local: `pebble_tile_repack.py` on
`~/T64-build/pebble-work-20261201/pack.base.gptq.t64p` (read only) into
`~/T64-build/rspopt-20261201/out/`, then `pebble_gemv_v2.py check` on all its
blocks. The re-packed tile SHA is `b224bcc8…` (as expected by the lead), and
v2 is bit-exact on every block: 396,424 rows, 0 mismatches, scale exponents
15..25 (inside the 14..30 contract), no 6-bit all −32 rows. The width
histogram and therefore the cycle count are the same as the policy pack.

## 8. Next actions

1. Run the v2 kernel in Ares (functional + Ares cycle counters) with the
   T-22/T-23 harness; then on console. Until then cycles stay SIM-PIPE-UNVALIDATED.
2. Write the per-group coefficient prologue (224 B table) and the final
   lo/hi → int32 interleave; count both.
3. Adopt T64TIL03 in `pebble_tile_repack.py` / `pebble_tile.c` (C decoder for
   the new layout) if the lead accepts the +13,000 B.
4. Remove the ~5 SU-only cycles at iteration start (prefetch planes 2–3 in the
   previous iteration; needs 2 more registers).
