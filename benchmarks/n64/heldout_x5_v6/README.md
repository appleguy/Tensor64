# X5 v6 synthetic MoE expert-streaming variant

Select `X5V6_MOE_E=0|8|14` with `scripts/build_heldout_x5_v6.py --moe-e E --builds g3l2`. **E=0 keeps the original dense 1344-wide model and golden expected.json**. E=8 and E=14 use a shared 672-wide FFN plus a top-1 routed 672-wide expert for each of six physical layers. The Engram stand-in is unchanged. These are seeded synthetic model weights and deterministic routing, **not trained MoE quality**; ROM build/host oracle results are not physical performance evidence.

## Cartridge / PI layout

Each `x5v6_core_g.bin` has magic `T64MOE01`, two physical-layer entries in a 64-byte header, and an entry `(shared_off, shared_bytes, expert_off, expert_bytes)` for each layer. Each layer stores **one aligned shared attention + shared FFN record, followed by E aligned, fixed-stride FFN expert records**. Every record contains WG, WU and WD codes/scales; all offsets and strides are 64-byte aligned. The WD matrix is **512 × 672**, encoded as ten complete 64-column tile groups and one *compact 32-column* group. It is **not** serialized as 512 × 704. See `scripts/x5v6_moe.py:27` (tile truncation), `scripts/x5v6_moe.py:98` (group header) and `scripts/x5v6_moe.py:125` (extent/alignment validation); `x5v6_main.c:232` validates the same directory on the guest.

The existing **three-slot** PI ring is preserved. Logical load `k = token * 2G + group * 2 + layer` owns slot `k % 3` until the layer's **last loop** finishes. With MoE, one logical load issues two consecutive PI reads into the *same* slot: shared record into its beginning, then only the selected expert into `slot + shared_bytes`. No extra ring slot, no full expert bank in RDRAM. The chain does not finalize or free the slot between the two reads. See `x5v6_chain.h:64` (two-phase completion), `x5v6_main.c:449` (shared DMA), `x5v6_main.c:497` (expert DMA), `x5v6_main.c:334` (matrix mapping). Test `test_moe_chain.c` exercises deferred second DMA and single-in-flight invariants.

At G3R2, the receipts estimate **8,272,896 PI bytes/token** for both E=8 and E=14, versus **8,272,128** for dense F1344, a difference of **768 B/token** due to alignment. Each logical load has two hardware DMA operations; 6 loads/token means 12 PI DMA operations/token.

## Routing / oracle

The row backlog's `route_mode=per_layer` ties a physical layer's selected expert **across both loops**; it is not per-step routing. `prev_token_early` computes routes for token `t` from token `t-1`'s state **after the first shared pass** (group 0, loop 0, layer 0, before that layer's routed expert). Position zero selects expert 0. The deterministic hash router is `x5v6_moe.h:20`. The staged decoder core publishes next-token routes at `scripts/x5v6_moe_core_patch.py:38`, and guest `x5v6_main.c:856` places them in a route table for PI issue. Routing never depends on token `t`'s compute, so there are **no lookahead mispredictions**. The host oracle uses the *same C route header* and E-specific expert bank; `host_oracle.c` computes the four timed token IDs and FP32-logits CRC32s. A separate Python reference checks the hash routing contract.

The RSP uses ten full INT4 WD tiles, and CPU adds the final compact 32-column Q15 tile with matching signed floor semantics (`x5v6_main.c:169`; `benchmarks/n64/kernels/gemv_i4.c`). `test_moe_tail.c` compares every 672-column output to an independently 704-column zero-padded reference.

## Verification boundary

Builder outputs provide ROM/ELF SHA-256, expected.json, manifest.json, staged source/host oracle, ROM asset offsets, SDRAM image size (limit 64 MiB) and conservative RDRAM estimate (strict 7,597,480 B; stretch 8,357,228 B). Host invariants and native MIPS compilation are **offline only**. The separate codesign HIL owner must freeze predictions and acquire console lock before any physical validation. Do not treat the simulator's ~582–584 ms/token as a measured result.

# SC64 BRAM overlap for CDB3 (x5 v6, host-build only)

**Evidence state:** This is a *software candidate*, not a physical CDB3 measurement. The SC64 BRAM mechanism was separately demonstrated with strict physical evidence in `docs/research_notes/2026-10-21_sd_pi_overlap_physical_results_v1.md`. The target here is a held-out physical comparison by the authorized console owner. Do **not** interpret the ROM receipt or the `~5.4 ms/token` overlap-probe delta as a measurement of this specific runtime.

## Construction and schedule

`scripts/build_heldout_x5_v6.py:362-371` adds `--sd-bram` only for `--builds g5l2 --engram real`. It produces exactly `p5_sd8_hold_steady` (libcart, in the same ROM, as the control) and `p5_sd8_bram_steady` (raw BRAM lookahead), preserving the default build's existing case set. `benchmarks/n64/heldout_x5_v6/Makefile` guards the policy under `X5V6_SD_BRAM=1`.

One token's eight Engram sectors must be ready before the consumer's layer pass 1 (`x5v6_main.c:839-857`). Therefore `x5v6_sd_bram_sched.h:1-21` plans **token N+1** during the ten weight transfers of token N: at gap 0 issue sector 0, at gaps 1..7 copy sector j-1 from BRAM to RDRAM and issue sector j, at gap 8 copy sector 7. Two further weight loads provide slack. Every config-space issue and BRAM copy is performed while the PI chain is gated and idle, never within another weight DMA. `x5v6_main.c:427-475` marks the gap in the PI completion ISR and services it in main; the ISR does not use libcart or issue a DMA. The raw SC64 `SECTOR_SET/SD_READ` path, MCU BUSY check, and 512-byte copy use `x5v6_main.c:555-633` and reproduce the probe's fast 5/5/15/1 BRAM copy timing.

The first prefill token bootstraps using libcart, and `x5v6_main.c:636-660` drains any not-yet-delivered sector at the next token's handoff, accounting for exposed time instead of silently dropping it. At `x5v6_main.c:670-726`, the delivered rows are copied to stable `sd_buf` for pass 1; lookahead runs into separate BRAM delivery buffers. The BRAM slot is recycled only after a finished copy. RDRAM has one scratch 4 KiB delivery buffer and a 16 KiB four-token integrity snapshot, beyond the original `sd_buf` and readback arrays.

## Integrity, accounting and acceptance

The ROM performs a byte-for-byte libcart re-read of **every BRAM-delivered 512-byte sector**. Prefill re-reads run before the next prefetch, outside the timed steady block; the four timed tokens are snapshotted and re-read after the window closes (`x5v6_main.c:663-707, 1210-1219`). Any error fails the case; bit-exact Engram replay is still independently checked by the existing host verifier.

`x5v6_main.c:1359-1366` emits `X5_SD_BRAM` for each timed token (reads issued, BUSY at next-token handoff, BRAM-copy ticks, exposed issue/wait ticks) and a total (raw issued/copied, matched/mismatched re-reads). The trace adds `BRAM_COPY_BEG/END` at `x5v6_trace.h:31` and `x5v6_main.c:605-615`. `experiments/t64_quality/verify_heldout_x5_v6.py` enforces 8 delivered sectors per timed token, 127 x 8 raw reads/copies and successful re-reads across 128 prompt tokens, control-versus-BRAM trace policy, and no overlapping PI copies/weight DMAs. Host schedule tests live in `test_x5v6_sd_bram_sched.c`, with negative verifier cases in `experiments/t64_quality/test_heldout_x5_v6.py`.

The ROM/ELF receipts and RDRAM **estimate** are under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_bram/`. The accepted prior physical real Engram CDB3 high-water was 8,117,872 bytes and must be rechecked for the extra staging memory. Runtime changes needed a link-layout separation to preserve the enforced `attention:lrintf` I-cache non-alias check; builder must pass that audit. Neither ROM generation nor host verification replaces a physical trial.

## Build (no console access)

```sh
# From this isolated detached worktree; never the canonical checkout
python3 scripts/build_heldout_x5_v6.py --builds g5l2 --engram real --sd-bram \
  --output-root /Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_bram/final
uv run --offline --no-project --with pytest --with numpy python -m pytest -q \
  experiments/t64_quality/test_heldout_x5_v6.py \
  experiments/t64_quality/test_heldout_x5_v6_engram_real.py
```

The separate physical-console owner must freeze predictions, hold the HIL lock, run strict captures, and only then update CDB3 measured runtime and the t64_19 held-out H5 grade.
