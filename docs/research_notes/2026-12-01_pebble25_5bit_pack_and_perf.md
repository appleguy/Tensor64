# Pebble-25M: 5-bit pack path and current performance (2026-12-01)

Seat `tensor64-lead`, Mac Studio only. Evidence classes are kept apart:
**ANALYTIC** = ledger arithmetic over the measured 19.467979 MB/s PI prior and exact
shapes; **MEASURED-HOST** = this Studio's CPU, PI simulated in RAM; **MEASURED-PHYS**
= physical N64 + SummerCart64. No console, SC64, GPU or N64 toolchain was used.
The pinned checkpoint is on the Mac Pro (`/Volumes/NVM/...`), so the real
FP32-checkpoint policy pack is still not built; everything below is either the
existing W6 pack or a policy-shaped pack rebuilt from it.

## 1. Current performance, one table

| policy | payload B | π_B/token | s/token | tok/s | KL (192 pos) | argmax | gate at τ*=0.54917 |
|---|---:|---:|---:|---:|---:|---:|---|
| **adopted λ=0.01** | **18,361,720** | **14,820,336** | **0.761267** | **1.313599** | 0.017615 (−67.09 %) | 175/192 | **PASS** |
| λ=0.03 fallback | 16,880,520 | 13,338,624 | 0.685157 | 1.459519 | 0.040574 (−24.20 %) | 170/192 | fail (1.2241) |
| uniform W5 | 16,619,400 | 13,080,752 | 0.671911 | 1.488292 | 0.053529 | 171/192 | PASS (defines τ*) |
| uniform W6, all-slimmed | 19,785,000 | 16,247,296 | 0.834565 | 1.198229 | 0.010867 | 181/192 | — |
| uniform W6, staged ROM (FP32 state) | 19,785,000 | 18,882,464 | 0.969924 | 1.031008 | 0.010867 | 181/192 | — |
| uniform W4, all-slimmed | 13,453,800 | 9,917,504 | 0.509426 | 1.962992 | 0.22102 | 149/192 | — |
| uniform W8, all-slimmed | 26,116,200 | 22,594,432 | 1.160595 | 0.861627 | 6.87e-4 | 190/192 | — |

All s/token and tok/s above are **ANALYTIC** at the ledger's 19,467,979.068 B/s
PI prior. The held-out (report-half) KL for the adopted policy is **0.015859
(−62.99 % vs W5)**; the 192-position figure is the comparability number, not an
unbiased estimate. The staged ROM is W6 with FP32 SSM/conv state, which is why
its s/token is 0.969924 and not 0.834565.

One refinement measured today (KV INT8 section below): the KV INT8 line needs
8,192 B of fp16 scales, so the fully-costed policy is π_B 14,828,528 B,
**0.761688 s/token, 1.3129 tok/s** (+0.055 %). The table below keeps the
ledger's 311,296 B line so it reconciles with
`PEBBLE25_POLICY_DECISION.json`; the 0.06 % difference is not a disagreement.

### Where the adopted policy's 0.761267 s/token comes from

| term | W6 base (staged ROM) | λ=0.01 | delta |
|---|---:|---:|---:|
| code payload | 18,993,600 | 17,570,320 | −1,423,280 |
| scales (FP16) | 791,400 | 791,400 | 0 |
| pinned code (resident) | 875,520 | 3,132,416 | −2,256,896 |
| KV at 128 | 622,592 | 311,296 | −311,296 |
| conv ring | 141,312 | 70,656 | −70,656 |
| embed row | 480 | 480 | 0 |
| **π_B/token** | **18,882,464** | **14,820,336** | **−4,062,128** |
| **s/token** | **0.969924** | **0.761267** | **−0.208657** |
| **tok/s** | **1.031008** | **1.313599** | **+0.282591** |

The policy's 5 matrices pinned are `blocks.3.fc1`, `blocks.3.wo`,
`blocks.4.mixer.out_proj`, `blocks.7.fc1`, `blocks.7.wo` (3,132,416 B, 640 B
under the 3,133,056 B cap). The stream is 17,570,320 − 3,132,416 = 14,437,904 B;
plus KV 311,296 + conv 70,656 + embed 480 = 14,820,336 B exactly.

### Measured-host control (this Studio, not N64)

Host timings on this Studio move with machine load, so the table gives two
interleaved sessions rather than one number.

| pack | file B | quantized payload B | median ms/token, session A (9 runs) | median ms/token, session B (7 runs) |
|---|---:|---:|---:|---:|
| staged W6 `w6g64.t64p` | 20,024,832 | 19,785,000 | 6.504 (4.463–11.197) | 11.430 (10.014–22.028) |
| policy-shaped from W6 | 18,601,552 | 18,361,720 | 7.241 (5.113–11.661) | 12.337 (11.669–13.778) |
| policy-shaped, KV INT8 | 18,601,552 | 18,361,720 | 7.851 (5.127–10.693) | — |

MEASURED-HOST only: the PI stream is simulated in RAM, so these are not N64
numbers. The earlier 28.797 ms/token figure in
`2026-11-26_n64_upsized_design.md` was a different host. Within each session the
policy-shaped pack is 6–11 % slower than W6 despite 7.2 % fewer bytes: 5-bit
unpacking costs more CPU per code than 6-bit, and the host demo streams the
whole payload (no pinned set), so it does not see the policy's π_B saving. On
N64 the PI stream is the wall, so the trade is different; the RSP tile decoder
is the intended path, not this CPU loop.

### KV INT8: fidelity and byte cost (MEASURED-HOST)

The adopted policy's 0.761267 s/token assumes KV INT8 (311,296 B at ctx 128),
but the core stored KV as fp32, so the fidelity of that state point was
unmeasured. `PB_KV_INT8=1` adds a per-head-per-position symmetric int8 cache
(scale = amax/127, factored out of the dot product) behind a compile-time flag;
the default path is unchanged.

Same 32-token sequence, same policy-shaped pack, logits dumped by
`host_parity` from the fp32-KV and int8-KV builds:

| metric | value |
|---|---:|
| positions | 32 |
| mean KL, int8 KV vs fp32 KV | **0.000229 bits** |
| max KL | 0.002496 bits |
| argmax agreement | 31/32 |
| max abs logit difference | 0.190 |

The one flip (position 24) is a near-tie: 3.9306 vs 3.9082, a 0.022 gap. For
scale, the weight-quantization KL of the adopted policy is 0.017615 bits, so
this KV effect is ~1.3 % of it on this sample. It is **not** the 192-position
quality set and the reference is the W6-derived pack, not the FP32 checkpoint;
treat it as a first measurement, not a gate result.

Byte cost: 311,296 B codes + 8,192 B fp16 scales (2 layers × 2 × 8 heads ×
128 positions × 2 B) = **319,488 B**, i.e. +8,192 B over the ledger's KV line.
π_B becomes 14,828,528 B (+0.055 %), s/token 0.761688 (+0.000421 s). The ledger
price is therefore optimistic by ~0.06 %, not wrong in kind.

### Physical

**No Pebble-25M physical measurement exists.** Both 2026-11-27 attempts
(`518d1a1a…`, `dafbd45f…`) uploaded and opened the debug channel, but the guest
never printed a row; the console needed a power cycle. `physical_measurement_taken:
false` in both receipts. The frozen prediction for the staged W6 ROM remains
0.969924 s/token (1.031 tok/s); the λ=0.01 pack predicts 0.761267 s/token
(1.314 tok/s) once a ROM carries it.

## 2. What changed today: the 5-bit path

The adopted λ=0.01 pack is **37.7 % 5-bit code bytes** (6,630,000 B of
17,570,320 B; seven matrices, including all six 2707×608 `in_proj`). Before
today the packer had no 5-bit mode (`bits must be 4, 6 or 8`) and the guest's
generic `pb_code_at()` treated any non-6/8 width as 4-bit, so a 5-bit pack would
have decoded silently wrong. The missing pieces are now in:

- `scripts/build_pebble_pack.py`: 5-bit quantize (`qmax=15`), 5-bit pack/unpack
  (8 codes → 5 bytes, LSB-first, 64-code groups byte-aligned), a packer
  roundtrip check for every quantized tensor, `--bits 5`, and `--policy` to read
  `bits_by_matrix` from a receipt such as `PEBBLE25_POLICY_DECISION.json`.
  The 5-bit bit order is **byte-identical to the W5 quality probe's
  `pack_signed_group64`**, so this is the measured W5 representation.
- `benchmarks/n64/pebble25_demo/pebble_internal.h`: `pb_code_at()` 5-bit branch
  (sign-extended).
- `benchmarks/n64/pebble25_demo/pebble_core.c`: 5-bit bulk matvec path, 8 codes
  per 5-byte group with 32-bit-only shifts (no 64-bit variable shift on VR4300).
- `scripts/pebble_pack_ref.py`: 5-bit dequantization; the `tensor_adapter`
  import is now lazy so the pack reader works on the Studio.
- `benchmarks/n64/pebble25_demo/main.c`: `mallinfo()` is guarded for host
  builds (macOS has no newlib `mallinfo`), restoring the host control.
- `scripts/pebble_policy_pack.py`: builds a policy-shaped pack from an existing
  pack when the FP32 checkpoint is not mounted.
- `scripts/pebble_tile_repack.py`: canonical pack → `T64TIL02` RSP tile+plane
  layout, exact byte total, round-trip checked per tensor.
- `benchmarks/n64/pebble25_demo/pebble_tile.{c,h}` and `host_tilecheck.c`: C
  reference decoder for the tile layout, bit-exact against the canonical row
  decoder over all 24,428,224 quantized values.
- `benchmarks/n64/pebble25_demo/host_decodebench.c`: host decode-cost
  comparison, tile 0.63× the canonical row decoder's ns/code.
- `benchmarks/n64/pebble25_demo/pebble_ops.c` + `pebble_core.{c,h}`: optional
  `PB_KV_INT8` cache (per-head-per-position int8, scale factored out), default
  path unchanged; first host fidelity measurement 0.000229 bits mean KL.

### Verification

- Policy-shaped pack from the local W6 pack:
  **18,361,720 B quantized = 17,570,320 code + 791,400 scales**, exactly the
  ledger; widths **4-bit 194,560 / 5-bit 6,630,000 / 6-bit 10,745,760**.
  File size 18,601,552 B (the extra 239,832 B is the 233,944 B F32 resident
  tensors plus header/table/alignment). SHA256
  `1ddf4211040846fea9d446f9c7140b346efc0290d471ec139fb34dd6d835d015`.
- The CLI (`--policy`) and the script produce the same pack byte-for-byte
  (same SHA), so the policy path is deterministic.
- C vs Python parity on the policy pack: `pb_row_decode` and `pb_matvec` match
  the NumPy reference exactly (9 significant digits) for 5-bit
  `blocks.0.mixer.in_proj.weight`, and for 4-bit `blocks.3.wo.weight` and
  6-bit `blocks.0.mixer.out_proj.weight` as controls.
- Host demo runs the policy-shaped pack end-to-end: 5 prompts × 20 tokens,
  `PEBBLE_DONE ... pack_bytes=18601552 ... budget=ok`, median 12.337 ms/token.
  The text is coherent-but-repetitive, as expected from a W6-derived pack.

The policy-shaped pack is **not** the adopted quality pack: it re-quantizes the
already-quantized W6 values. The real pack must be built from the pinned FP32
checkpoint (SHA `6bf534a8…88188038`):

```sh
python3 scripts/build_pebble_pack.py --model 25M \
  --source <pinned-checkpoint.safetensors> --out pack.t64p \
  --policy archive/paperclip-workspace/lead/pebble25-opt/PEBBLE25_POLICY_DECISION.json
```

That command needs the Mac Pro checkpoint; the Studio has only the W6 pack.

### 2.1 RSP tile+plane re-packer (turn-08 deliverable #5)

`scripts/pebble_tile_repack.py` converts a canonical `T64PBL01` archive into the
layout the RSP GEMV wants: per 8×64 tile, a 256 B low-nibble tile in
`[j][lane]` word order (`word(j,lane) = OR_k lo(lane, j*4+k) << 4k`, the same
convention as `experiments/t64_quality/e2e_decoder_v1/blobfmt.py`), then a
K-bit high plane in the same order (5-bit: 16 nibbles, 4 high bits per nibble;
6-bit: 16 bytes, 4 two-bit fields; 4-bit: absent), then one big-endian FP16
scale per row. Per row per 64-column group that is **34 / 42 / 50 B** for
4 / 5 / 6-bit, so the byte total is invariant:

- policy pack → tile pack: **18,361,720 B quantized**, exactly the canonical
  payload (file 18,601,552 B, SHA `e22aac6d…`).
- Codes and scales round-trip exactly for all 21 quantized tensors, including
  the partial 8-row block of the 2707-row `in_proj` (last block 3 rows).
- Container `T64TIL02`: same 80 B header and 84 B entries, `flags` bit 0 = 1;
  quantized entries carry the scales inside the tile (`scale_off =
  scale_bytes = 0`). An independent header parse recovers 68 tensors, table at
  80, data at 5,792, group 64.

**Revision (same day):** the first cut stored the tile in `[j][lane]` word order
(one `lqv` = one `j` across eight rows), which suits the C oracle but forces a
row loop to load its 16 halfwords with 16 strided loads. `T64TIL02` stores the
rows of each 8-row block one after another, so one row's 16 halfwords are
contiguous and the RSP loop needs two `lqv`, one or two `llv` and one `lh`.
Byte counts per row (34/42/50) and the 18,361,720 B total are unchanged; the
tile pack SHA is now `1806bb46…` and `host_tilecheck` is still bit-exact
(`values=24428224,mismatches=0`). The RSP kernel and its instruction count are
in `2026-12-01_pebble25_rsp_tile_gemv.md`.

This is the offline re-packer only; the RSP count is a separate pipe-model
result, not a timing measurement.

`benchmarks/n64/pebble25_demo/pebble_tile.c` is the C reference decoder for the
layout (`pb_tile_block`, 4/5/6-bit, scale ×1/1024 as in the canonical pack), and
`host_tilecheck.c` compares it against the canonical `pb_row_decode` over every
quantized tensor. Result: **24,428,224 values, 0 mismatches, max |diff| = 0** —
bit-identical, including the 4-bit `wo`, 5-bit `in_proj` and 6-bit `out_proj`
controls. Build and run:

```sh
make -C benchmarks/n64/pebble25_demo -f Makefile.host \
  BUILD_DIR=/tmp/t64pebble tilecheck
/tmp/t64pebble/host_tilecheck pack.t64p pack.tiles.t64
# TILECHECK,tensors=68,values=24428224,mismatches=0,max_abs_diff=0,ok=1
```

The first version of the C decoder read the 4-bit scale pointer past a
nonexistent high plane and failed 341,966 values; the Python tile decode was
already exact, which localised the bug to the C side. That is the value of two
independent decoders: the re-packer's own roundtrip cannot catch a layout that
is self-consistently wrong.

### 2.2 Host decode cost, tile vs canonical (MEASURED-HOST)

`host_decodebench.c` decodes all 25,324,800 padded codes of the policy pack
through both C decoders, 5 repetitions, same compiler and flags:

| decoder | ns/code | ratio |
|---|---:|---:|
| canonical row (`pb_row_decode`) | 0.600–0.608 | 1.00 |
| tile (`pb_tile_block`) | 0.378–0.383 | **0.63** |

The tile decoder is ~1.6× faster per code on this Studio CPU, consistent with
its fixed shifts and block locality versus the canonical per-element
bit-width branch. This is a **host CPU** number only: the RSP is a different
engine, and the C tile decoder is a clarity-first reference, not the kernel.
It does not change any s/token figure.

## 3. What this does and does not change

- **Does:** the adopted λ=0.01 pack can now be expressed, packed, decoded and
  host-run at its exact 18,361,720 B payload, and re-packed into the RSP
  tile+plane layout at the same byte total. The 5-bit gap that made a
  6-bit-only decoder insufficient is closed on the CPU/demo path. The KV INT8
  state point now has a first fidelity measurement (0.000229 bits mean KL,
  31/32 argmax) and an exact byte cost (+8,192 B scales, +0.055 % π_B).
- **Does not:** no N64 timing changed. The 0.761267 s/token is still ANALYTIC.
  The RSP tile+plane decoder (turn 08) has a pack format but no kernel; this
  pack is the canonical row-major archive, and the tile re-packer is the bridge.
  The KV measurement is 32 positions on a W6-derived pack, not the 192-position
  quality set on the FP32 checkpoint.
- **Risk to carry:** the policy's 5-bit CPU path is ~8 % slower than W6 on this
  host. At 1 tok/s the PI saving is 73.1 ms/token (1,423,280 B at 19.468 MB/s),
  but the CPU decode cost is not measured on N64. The turn-08 RSP budget is
  **44,413,607 cycles = 1.754 instr/code** for this pack; the CPU demo is a
  bring-up path, not the budget holder.

## 4. Next actions (in order)

1. **Build the real policy pack** from the pinned FP32 checkpoint on the Mac Pro
   with the command above; verify 18,361,720 B and the width histogram.
2. **Rebuild the demo ROM** with that pack (needs the N64 toolchain; absent on
   the Studio) and run mode C physically after the console power cycle. Frozen
   prediction: 0.761267 s/token (1.314 tok/s) for λ=0.01; 0.969924 s/token
   (1.031 tok/s) for the currently staged W6 ROM.
3. **RSP kernel for the tile+plane layout**: the re-packer and the bit-exact C
   reference decoder exist (`scripts/pebble_tile_repack.py`,
   `pebble_tile.c`, `host_tilecheck.c`); next is the RSP GEMV that consumes the
   layout, then a cycle count against the turn-08 budget of 44,413,607 cycles
   (1.754 instr/code). This is the turn-08 deliverable #5 follow-on and the next
   Studio-local step.
4. **KV-INT8 fidelity** now has a first host measurement (0.000229 bits mean KL
   over 32 positions, 31/32 argmax, +8,192 B scales). It still needs the
   192-position quality set and the FP32-checkpoint pack before it can be
   called a gate result.

## 5. Reproduce

```sh
# host control (W6)
make -C benchmarks/n64/pebble25_demo -f Makefile.host \
  BUILD_DIR=/private/var/folders/.../t64pebble all
.../pebble_host_demo benchmarks/n64/pebble25_demo/obj/fsroot/pack.t64p \
  benchmarks/n64/pebble25_demo/obj/assets/prompts.bin \
  benchmarks/n64/pebble25_demo/obj/assets/vocab.bin

# policy-shaped pack from the local W6 pack
python3 scripts/pebble_policy_pack.py \
  --source-pack benchmarks/n64/pebble25_demo/obj/fsroot/pack.t64p \
  --policy archive/paperclip-workspace/lead/pebble25-opt/PEBBLE25_POLICY_DECISION.json \
  --out /tmp/pebble25_policy.t64p

# RSP tile+plane re-pack (exact 18,361,720 B quantized)
python3 scripts/pebble_tile_repack.py \
  --pack /tmp/pebble25_policy.t64p --out /tmp/pebble25_policy.tiles.t64
```

The NumPy steps need a Python with NumPy; this Studio used
`/Users/tech/NVM/Runtime/Hindsight/venv/bin/python` (NumPy 2.5.5). The system
`/usr/bin/python3` has no NumPy.

## 6. Result (2026-12-09): five-bit records on the console

**MEASURED-PHYS.** The T64TIL05 repack, the 5-bit RSP kernel and the CPU
decode are all implemented; the console run is `s3y10-w5` ROM `53bef43e`
(17 MB EMU_LOG-free build) on E3fix gateware `ceea59df`, pack
`w5g64_til05_sr.t64p` (16,423,040 B, sha256
`9c67441e6db4aca0853437dd3623a3e694c1ab9b278a42e96f46b8e62f3a9638`,
45,994 full 320-B records + 3,506 tail 192-B records, code 15,391,232 B,
scales 792,000 B in one contiguous region after all code).

| per token | 6-bit (`b8bf8fb7`) | 5-bit (`53bef43e`) | delta |
|---|---|---|---|
| ms/token | 924.597 | **902.222** | **-22.375** |
| PI bytes | 18,338,496 | 15,402,768 | -2,935,728 |
| PI busy hi | 840.683 | 718.725 | -121.958 |
| RSP busy | 621.117 | 559.832 | -61.285 |
| recomb_in_rsp | 465.548 | 418.915 | -46.633 |
| cpu_ms (row) | 857.005 | 831.111 | -25.894 |
| rsp_ms (row) | 66.918 | 70.852 | +3.934 |
| exposed RSP wait | 100.705 | 94.262 | -6.443 |
| scan_ms | 292.828 | 291.528 | -1.300 |
| stage_ms | 81.941 | 36.683 | -45.258 |
| recomb_ms | 515.789 | 455.640 | -60.149 |
| stall_ms | 39.395 | 0.132 | -39.263 |

The byte cut behaves as predicted on the bus (-122 ms of PI busy, 15.40 MB at
the measured 22.86 MB/s), but only -22 ms reaches wall time because the CPU is
now the wall: scan + recombine is 831.1 ms of the 902.2 ms token, and the
exposed per-tensor RSP drain is 94.3 ms. As PI shrinks below CPU busy the
overlap that hid CPU work disappears, so further byte cuts are worth less than
1:1 until CPU work or the drain is cut.

**Functional gate.** Console `out=` ids match 160/160 against all three
independent references: the ares RSP run (`w5rsp.z64`, same kernel), the host
fixed-point model of the kernel (`make -f Makefile.host rsp` with
`PEBBLE_W5=1 PEBBLE_EXACT_FIT=1 PEBBLE_SCALES_RESIDENT=1` plus the guest's
demo flags, `pb3_ref`), and the
plain host CPU float decode of the canonical pack `w5g64.t64p`. The quality
gate is unchanged from section 3: KL 0.053529, argmax 171/192, PASS at
tau* = 0.54917.

**Repack gotcha.** The first TIL05 pack interleaved scales per tensor; the
guest preloads one `[min scale_off, max scale_off)` span, so every tensor
after the first hit `model_init` (`PBINIT,fail=pre_sc`). `pebble_til05_pack.py`
now emits all code streams first and all scale arrays contiguously after them.

## 7. Depth-2 pipeline and native scale read (2026-12-09)

Two RSP-path changes on top of the W5 pack, both numerics-preserving:

- `PEBBLE_PIPE_DEPTH=2`: one more group in flight, so the CPU recombines g-2
  while g-1 and g run. Host oracle 160/160 vs depth 1, Ares 160/160, console
  160/160 on the repeat run.
- `PEBBLE_RECOMB_NATIVE`: read the FP16 scale straight out of the out record
  instead of rebuilding it through a float multiply path; bit-identical for
  exponent 1..30. (`PEBBLE_RECOMB_FIXED3` had no implementation and is gone.)

| console run | ms/token | recomb | wait | scan | pi_busy | ids |
|---|---:|---:|---:|---:|---:|---|
| W5 depth 1 (`53bef43e`) | 902.222 | 455.640 | 94.262 | 291.528 | 718.725 | 160/160 |
| W5 depth 2 (`ef412ca9`) | 893.613 / 893.548 | 458.396 | 79.126 | 389.0 | 719.8 | 160/160 (run 1 had an excursion at token 89) |
| W5 depth 2 + native (`4553f490`) | 888.893 | 424.087 | 109.740 | 389.383 | 722.792 | 160/160 |
| **W5 depth 2 + native, reorder fix (`43c60e26`)** | **881.062** | **426.096** | **106.346** | **388.075** | **722.042** | **160/160** |

The reorder that puts `resident_init` before `pb_stream_init` (so the ring is
sized on the heap residency leaves) broke the default budget: the zero-budget
early return tested `pb_stream_enabled()`, which is false before the ring
exists, so a build with `PEBBLE_RESIDENT_BYTES=0` still loaded 1.83 MB of
residents and starved the ring to 0 slots (`PEBBLE_RESIDENT,bytes=1827840`,
`PEBBLE_STREAM,slots=0`), then failed at prefill. The fix keys that return on
the compile-time budget. Host gate 160/160 with `resident=0`, ring 64 slots
(17 linear); the console run above reproduces the best boot plan and is the
new best wall. `4553f490` predates the reorder, which is why it was clean.
| recomb-skip twin (`0d5f9c1d`) | 820.004 | 11.300 | 606.668 | — | 708.1 | PI-bound floor |

The one depth-2 excursion (out=287 vs 1234 at token 89, ids 91-96 differed,
re-merged at 97) did not reproduce in two later runs; treat depth 2 as
carrying a rare nondeterministic race and keep the host/Ares/console id gate.

**Residency is measured and rejected.** The ring and whole-tensor residency
compete for the same heap. Allocating residency before the ring (so the ring
sees only the *streamed* groups) and copying only the code stream when the
scales are preloaded still loses:

| resident B | ring slots | ms/token | pi_busy | stage | ids |
|---:|---:|---:|---:|---:|---|
| 0 | 17 | 888.893 | 722.792 | 35.385 | 160/160 |
| 462,080 | 13 | 893.594 | 691.150 | 39.864 | 160/160 |
| 1,041,408 | 8 | 935.261 | 668.226 | 89.356 | 160/160 |

PI busy falls by exactly the bytes removed (~21.5 MB/s), but the ring
lookahead loss costs more: at 8 slots the per-tensor tail wait reappears as
stage/stall. The RDRAM that residency would need is the Mamba state: the
init-time `PEBBLE_ALLOC` line shows `ssm_state` 3,735,552 B of the 5,671,608 B
model phase (r_const 233,944, scales 792,000, KV 447,488, conv 141,312,
arena 69,740, slab 77,888). Freeing it means changing the state's precision,
which the scan kernel owns.
