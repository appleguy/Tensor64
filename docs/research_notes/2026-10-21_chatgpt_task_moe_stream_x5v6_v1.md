# MoE expert streaming on the N64: x5 v6 MoE variant ROM + bit-exact host oracle
class: repo-work
repo: /Volumes/NVM/AI Coding Projects/Tensor64
decision: Whether the MoE GPU pair (DMA_MOE8 / DMA_MOE14, SIM ~582-584 ms/token) is physically viable at the SIM cost; t64-codesign reviews the commits, runs the ROM on the console under the HIL lock with frozen predictions, and the result gates the long training run.

## Context (read these first; all paths are in the repo unless absolute)
- Owner goal: the largest, most capable N64-native LM at 1.0-1.5 tok/s, using SC64 SDRAM (64 MiB), PI, CPU, RSP and RDRAM fully.
  MoE stores many experts in cart SDRAM but streams only the routed one per layer, so PI bytes per token stay those of the dense model.
- Runtime to extend: `benchmarks/n64/heldout_x5_v6/` (x5v6_main.c, x5v6_ring_sched.h, x5v6_chain.h, x5v6_common.h, host_oracle.c,
  Makefile) and its builder `scripts/build_heldout_x5_v6.py` (synthetic seeded weights, host oracle, receipts) with tests
  `experiments/t64_quality/test_heldout_x5_v6.py` and verifier `experiments/t64_quality/verify_heldout_x5_v6.py`. The decoder core is
  `benchmarks/n64/e2e_decoder_v1/e2e_core.{h,c}` (INT4 GEMV in 64-column tiles, exact integer dot contract).
  Results of the current runtime: `docs/research_notes/2026-10-21_x5v6_physical_results_v1.md` (MEASURED-PHYS; 3-slot PI weight ring,
  IRQ-driven PI chain, one layer per slot).
- MoE rows: `experiments/t64_quality/codesign_row_backlog_v1.json` rows DMA_MOE8 and DMA_MOE14: COMBO_C4 base (3 groups x 2 physical
  layers x 2 loops, d 512, 8 heads / 2 KV heads, kv_share_loops), shared FFN 672 + top-1 of 8 or 14 experts of FFN 672, route_mode
  per_layer, moe_route_source prev_token_early (`experiments/t64_quality/moe_lookahead.py` docstring: the route for token t is known from
  token t-1's state after the first resident pass, so the expert can be prefetched about one token ahead; there is no misprediction).
  Check in `moe_lookahead.py` / `t64cs_hybrid.py` whether one expert serves both loops of a physical layer. If the trainer routes per
  step (loop) instead, stop after turn 1 and report it, since it doubles PI bytes.
- FFN 672 = 10.5 tiles of 64 columns: the trainer zero-pads the last tile (commit 0d31d61). The cart must store 672 columns, not 704, so
  the kernel needs a 32-column tail group (or a zero-pad in DMEM at load time, no PI cost). Cursor DECISION 14:4x 10-21 explains why.

## Task (one large job, in increments; commit after each step that passes its tests)
1. Build parameter `X5V6_MOE_E` (0 = today's dense behaviour, bit-identical to existing builds; 8 or 14 = MoE) in the builder and ROM.
   Cart layout per physical layer: shared block (attention + shared FFN 672) then E expert FFN blocks (672 wide each), all 64-byte
   aligned, stored at 672 columns. Keep the ring at one slot per layer load: a layer load = shared block + the routed expert (two PI
   DMAs into one slot).
2. Routing: a deterministic synthetic router with the prev_token_early contract (route for token t from token t-1's state after group 0
   layer 0; position 0 uses a fixed default), computed on the CPU in the oracle and the ROM identically. The PI chain must issue the
   routed expert's DMA from the route table without waiting on the current token's compute.
3. GEMV tail: support a 32-column last group in the INT4 GEMV path (CPU or RSP, whichever x5 v6 uses for that matrix), bit-exact to
   the host oracle; unit test with a 672-column matrix.
4. Host oracle + tests: extend host_oracle.c and the pytest suite so a MoE build's expected tokens/CRCs come from the oracle; add tests
   for the cart layout (offsets, alignment, 672 not 704), the route table and the tail group. `X5V6_MOE_E=0` must reproduce the
   existing expected.json files byte-for-byte.
5. Build g3l2 MoE-8 and MoE-14 ROMs (stand-in Engram) with receipts (`rdram_estimated_bytes` vs the strict tier 7,597,480 B and the
   limit 8,357,228 B; SDRAM bytes used of 64 MiB). Report the ROM sha256s and receipt paths.

## Definition of done
All existing x5 v6 tests pass unchanged; new tests pass; MoE-8 and MoE-14 g3l2 ROMs and receipts build; a short README section in
`benchmarks/n64/heldout_x5_v6/` explains the MoE layout and route contract with file:line references; the final answer lists commits,
test output, ROM paths/sha256 and anything left.

## Never touch
The canonical checkout (work only in your worktree); the physical console, SC64, USB, serial ports and SD card (no deployer, no
`sc64_*` scripts, no `run_*_physical.py`); `/Volumes/NVM/Tensor64-Private/working/**/captures` (read-only evidence); git push; any
other branch; WRX80. Build outputs go under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_moe/`. No time estimates in prose:
times come from the simulator or the console.
