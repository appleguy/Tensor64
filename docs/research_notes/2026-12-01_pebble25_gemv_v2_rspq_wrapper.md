# Pebble-25M RSP tile GEMV v2: RSPQ overlay + wrapper + Ares hash check (TASK A)

## RESOLVED 2026-12-01 8:20 PM PST (t64-lead review): EMU hash match 3/3

Ares (functional only, not timing), ROM sha256 `0c4f9f6c…3bfbc6` on
`mac.local:~/T64-build/rspk-20261201/benchmarks/n64/pebble25_rsp_v2/pebble_v2_ares.z64`:
4-bit `55038f67`, 5-bit `ebc141ba`, 6-bit `f6403bbe` all equal the host reference,
mismatches 0/112 each, `T64PB,DONE,ok=1`. Dispatch was never broken. Two wrapper bugs:

1. **DMAOut registers swapped.** libdragon `rsp_dma.inc` DMAExec does
   `mtc0 s0, COP0_DMA_RAMADDR` / `mtc0 s4, COP0_DMA_SPADDR`: **s0 = RDRAM, s4 = DMEM**
   (the q6 overlay does `move s0, a3; li s4, MP_OUT_LO`). Every DMAOut here had
   `li s0, <dmem>; move s4, k1`, so results went to low RDRAM (0x300) and raw_out stayed
   zero. The DMAIn calls were already correct.
2. **Output slot offset and stale accumulators.** The kernel is software-pipelined: block k
   is *added* onto `OUT0 + 32*k` (see its drain). The wrapper DMA'd from `PB_OUT` (the
   scratch, one slot early; this is why out0..3 = 0) and zeroed only the scratch. Fixed:
   zero scratch + nblocks slots per group, DMAOut from `PB_OUT0`.

The "body never ran" reading below was a diagnostics artifact: the entry dump went to the
same RDRAM base the group outputs overwrite, the post-loop dump went to `k1_end+544`
(= raw_out+992) while the CPU read raw_out+544, and both overflowed the 448 B raw_out.
`PB_DIAG_DMEM` is now off. The CPU-side diag prints in main_v2.c (which invalidate 1088 B,
past the end of raw_out) still need removing before production use.

---

## Original WIP report (superseded diagnosis kept for the record)

Status: **WIP / blocked on dispatch.** The wrapper builds, registers and submits one
RSPQ command per matrix, the test ROM boots in Ares and runs all three matrices
without crashing, but the overlay body never executes: every output is zero.

Lane: X (agent/project systems) with H (RSP kernel) — executor seat `tensor64-max`,
reported to t64-lead. Ares is used as **functional evidence only, never timing**.

## What works

| Item | Evidence |
| --- | --- |
| Kernel | `benchmarks/n64/rsp/pebble_tile_gemv_v2.S` (commit `c5e8e15b4`), sliced at build time by `extract_v2_slice.py`; the committed kernel is unchanged |
| Overlays | one per bit width (`rsp_pebble_tile_v2_b{4,5,6}.S` + shared `rsp_pebble_tile_v2_body.inc`); one RSPQ command runs one matrix slice (ngroups x nblocks) |
| Build | `make fixture && make all && make host-check` on `mac.local:~/T64-build/rspk-20261201`, `nice -n 10` |
| Fixture | `GROUPS=2 BLOCKS=7`; 3808 / 4704 / 5600 B (4/5/6-bit), `PEBBLE_V2_FIXTURE_MAX_BYTES 5600`; 7 is the largest block count that fits DMEM (8 would need 0x10A0) |
| Host reference | 4-bit `55038f67`, 5-bit `ebc141ba`, 6-bit `f6403bbe` (distinct, non-zero), from `host_ref_v2.c` over the same fixture |
| ROM | links `pebble_v2_ares.z64`, boots in Ares, prints all three `T64PB,MATRIX` lines and `T64PB,DONE,ok=0`, no crash |
| Registration | `T64PB,OVL,ids=10000000,20000000,30000000` = libdragon IDs 1/2/3 (`rspq.h`: returned ID is preshifted by 28) |
| Command | `T64PB,CMD,phys_blocks=03de30,words=6,w0=1003de30,w1=7,w2=2,w3=00043430,w4=0003f410,w5=4` — 6 words = 24 B, because `_rspq_write1` folds arg0 into the header word |

Overlay header read back from the runtime data image at `rsp_pebble_tile_v2_b4_data_start + 0x200`
(the first 0x200 B of that blob are the engine's own data segment, which libdragon
memcmp's before patching):

```
T64PB,HDR,state=0x0220/0x0200, state_rdram=0x03ab40, text_rdram=0x03a408,
         text_size=0x517 (+1 = 0x518 bytes), cmd_base=0x0020
```

`text_rdram = text blob + 0x288 = _ovl_text_start offset`, `cmd_base = 0x20` for
overlay 1 — i.e. the two values dispatch depends on are exactly right.

Command descriptor in the overlay data image at DMEM 0x210 is `0x18A2`:
size `0x18` = 24 B, target `(0xA2<<2) = 0x288` -> IMEM 0x1288 = `_ovl_text_start`
= `Pebble_Tile_GEMV_V2_B4`. Disassembly at that address is the wrapper prologue
(`move s7,ra`, arg loads, magic store, `jal DMAOut`).

## Symptom

```
T64PB,MATRIX,...,bits=4,...,hash=2e2238c5,expected=55038f67,mismatches=111,out0..3=0
T64PB,MATRIX,...,bits=5,...,hash=2e2238c5,expected=ebc141ba,mismatches=112,out0..3=0
T64PB,MATRIX,...,bits=6,...,hash=2e2238c5,expected=f6403bbe,mismatches=112,out0..3=0
T64PB,DIN,hdr200=00000000,00000000,magic2f0=00000000,00000000
```

`hdr200` is a full 544-byte copy of DMEM 0x200..0x41F that the RSP itself DMAs to the
output buffer on entry; it is all zero, and the post-loop copy is zero too. DMEM 0x200
should at minimum contain the loaded overlay header `0x022001ff`. So the command's
entry body did not run (not merely "the kernel produced no output"). `PB_VARS` (0x400)
is written unconditionally at the top of every group iteration, so zeros there rule out
"the loop ran but stored elsewhere".

## Hypotheses ruled out (and how)

1. **Wrong command size.** `rspq.h:_rspq_write1` writes `word0 = (ovl_id | cmd_id<<24) | arg0`
   then the remaining args; 6 arguments = 24 B. `PB_CMD_SIZE 24` is correct.
2. **Command never submitted.** `pebble_v2_run` calls `rspq_flush()` then `rspq_wait()`.
3. **Overlay registration failed.** Returned IDs are `0x10000000/0x20000000/0x30000000`,
   i.e. IDs 1/2/3 in the documented preshifted-by-28 form — registration succeeded and
   assigned one ID per overlay.
4. **Header not patched / text upload shifted.** First `T64PB,HDR` read `data_start`
   itself, giving `state=0x2010/0x8040` (the engine data prefix). Read at
   `data_start + 0x200` the header is correct, including `text_rdram = blob + 0x288`
   and `text_size = 0x518`, so `rspq_load_overlay` DMAs the wrapper (not the engine
   image) to 0x1288.
5. **Descriptor / jump target wrong.** DMEM 0x210 = `0x18A2` -> size 24, target 0x288
   (IMEM 0x1288), which is the command entry label.
6. **Arguments fetched from the wrong place.** `CMD_ADDR(off,size)` is
   `%lo(RSPQ_DMEM_BUFFER) + off - size` indexed by `gp` (= `rspq_dmem_buf_ptr`).
   objdump confirms `lw s1,208(gp)` (= header word, command+0) and `lw k1,224(gp)`
   (= command+16), matching the arguments printed by the CPU.
7. **Command entry points at the kernel slice instead of the wrapper.** `PB_CMD:` is
   the first label in `.text`; the sliced kernel (`#include PB_INC`) is appended after
   the wrapper's `jr s7`.
8. **Entry magic absent at 0x2F0.** Red herring: 0x2F0 lies inside `PB_COEF`
   (0x220..0x300), which the 224-byte coefficient DMA overwrites before the body ends.
9. **Reading DMEM after `rspq_wait`.** Not done: the `DIN/DMEM` lines are the RSP's own
   `DMAOut` copies in RDRAM (raw_out), so they are valid even though saved state is
   DMA'd out only on overlay switch.

## Remaining hypotheses (ranked)

- **H1 (primary).** Dispatch never switches to overlay 1: `RSPQ_OVERLAY_IDMAP[1]` /
  `RSPQ_OVERLAY_TABLE[1]` do not hold what the C return value implies, so
  `ovl_index == RSPQ_CURRENT_OVL (0)`, no overlay load happens, and the RSP executes a
  stale descriptor from the engine data image (DMEM 0x230), wandering back to
  `RSPQ_Loop` without running anything. Consistent with: no crash, no DMEM writes,
  correct CPU-side command.
- **H2.** The overlay text DMA lands correctly but the dispatch jump does not alias as
  assumed (PC 0x288 -> IMEM 0x1288); 0x288 would then hold stale IMEM and the RSP
  would run leftovers instead of the wrapper.
- **H3.** The body does run but the entry `DMAOut` from 0x200 (544 B, 16-byte aligned)
  is dropped, so both dumps read zero. H1's test also separates this: the body would
  leave non-zero loop state in the saved-state copy.
- **H4.** `rspq_init()` in this ROM loads an engine image that differs from the one
  embedded in the overlays, so the registration memcmp rejects the overlay while still
  returning an ID (needs libdragon `rspq.c` source to confirm).

## Next step (not yet run)

Distinguishing test for H1 vs H3: libdragon DMAs an overlay's saved state to
`state_rdram` when another overlay is loaded. b4 runs first, then b5 and b6, so after
the run `*(uint32_t *)(0x80000000 | 0x03ab40)` must hold b4's `PB_VARS`
(`s7, s1, s2, s3, s5`) if the body executed. Non-zero -> H3; zero -> H1/H2.

Then, if H1: print/verify `rspq_overlay_register` semantics against the loaded engine
(and consider `rspq_overlay_register_static`), or load the overlay once via an internal
command before the first real command.

## Repro (mac.local, `nice -n 10`, Ares under `flock`)

```bash
export N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export PATH=$N64_INST/bin:$PATH
cd ~/T64-build/rspk-20261201/benchmarks/n64/pebble25_rsp_v2
make fixture && make all && make host-check
cp pebble_v2_ares.z64 /tmp/run.z64
printf NZL | dd of=/tmp/run.z64 bs=1 seek=59 conv=notrunc   # Ares needs a non-zero NZL byte
flock /tmp/t64-ares.lock python3 run_ares_v2.py --timeout 60   # or /tmp/aresrun3.py <rom> 60 <log>
```

ROM for review: `mac.local:~/T64-build/rspk-20261201/benchmarks/n64/pebble25_rsp_v2/pebble_v2_ares.z64`
sha256 `32fb21e56b9099812683a8866246c1f28b9cb4450a12588055af7a8e900637c3`.

## Temporary diagnostics still in the tree (remove before the final commit)

- `PB_DIAG_DMEM 1` in `rsp_pebble_tile_v2_body.inc` (entry/post-loop DMEM dumps + magic).
- `T64PB,HDR/UC/DIN/DMEM/LATE` prints in `main_v2.c`; `dbg_words`, `dbg_cmd`,
  `pebble_v2_last_raw`, `pebble_v2_overlay_id` accessors in `pebble_v2_wrap.c`.
- `main_probe.c` + `make probe`.

## Files

`benchmarks/n64/pebble25_rsp_v2/`: `Makefile`, `rsp_pebble_tile_v2_b{4,5,6}.S`,
`rsp_pebble_tile_v2_body.inc`, `extract_v2_slice.py`, `gen_v2_fixture.py`,
`host_ref_v2.c`, `pebble_v2_coef.{c,h}`, `pebble_v2_tile.{c,h}`,
`pebble_v2_wrap.{c,h}`, `main_v2.c`, `main_probe.c`, `run_ares_v2.py`.
