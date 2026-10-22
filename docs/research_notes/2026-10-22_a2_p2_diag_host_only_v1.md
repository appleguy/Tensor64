# A2 P2 repeatable diagnostic ROMs, host-only (2026-10-22)

**Status: two HOST-BUILD diagnostic ROMs ready; zero new MEASURED-PHYS data.** Physical-console owner runs all sessions. No SC64 reservation, upload, reset, park or release was attempted here. **No root-cause fix shipped.**

## Failure being isolated

Owner's **MEASURED-PHYS** P2 quantized ROM `f0df2f48…` failed `p5_steady, j=1`: ID 4087 agreed, logits CRC **1eb3302a** vs oracle **aa99d1b3**. Guest and host route and top-two-margin tables agreed **40/40**; this excludes the original near-tie/argmax explanation for this run. Earlier raw-x P2 `346d7760…` had the same first failing case/token; P1 synthetic-routing strict passed. Owner capture (unchanged): `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/20261022T140022Z_r1_P2/`.

## Host-only diagnostic isolation

New independent opt-in builder `scripts/build_x5v6_a2_diag.py --variant P1|P2 --output-root <create-only-path>` sets **X5V6_A2_DIAG=1** only in its own staged Makefile. Original `scripts/build_heldout_x5_v6.py`, all production N64 sources, and legacy source/builder path are unchanged. Production P1 and P2 existing ROM SHA-256 values were verified unchanged. The legacy R3 identity remains covered by the accepted 5/5 proof, and the new builder is not in the production builder's source-hash file list. R5 graphics default-off tests passed.

- **Stage CRC (HOST-BUILD diagnostic):** `HOST,X5_A2_STAGE` from host oracle and `T64BENCH,X5_A2_STAGE` from guest, for timed decoded positions **124,125**, physical layers **0..9**, loops **0,1**, stages after attention, shared FFN, router, expert FFN, exactly **160 positions**. At layers other than group0/loop0/layer0, the after-router stage is a no-op checkpoint after shared FFN. CRC is over 512 big-endian float32 components of `s->x`. Samples collected within the timed token but all guest USB text emitted **after timed windows and before the decode_mismatch gate**.
- **Slot CRC (HOST-BUILD diagnostic):** as each load's first pass maps the streamed weights, KSEG1 (uncached physical RDRAM) full shared-layer and selected-expert records are checksummed **before ring reuse**. Expected CRC32 values are generated separately on the host from the original packed MoE group asset bytes, one per physical layer and expert. Guest emits `T64BENCH,X5_A2_SLOT` with physical/shared/expected and selected expert/expected for each layer at positions 124/125, 20 lines per case, after timed windows and before error exit. This directly distinguishes bad PI/RDRAM record content from later RSP/state divergence.
- **Polling control first:** `ring_steady` uses `POL_RING` with no PI ISR and the same four-token host-oracle logits/CRC as `p5_steady`. It runs FIRST, ahead of `p5_steady`, to preserve both outcomes if P5 subsequently fails. Followed by unchanged `p5_sd8_hold_steady` and `p5_sd8_sched_steady`. All four cases appear in diagnostic-only manifest/expected/header/guest ROM, no new SIM prediction.
- **Comparator:** `scripts/compare_x5v6_a2_diag.py --guest <guest_usb.log> --oracle <build/g5l2/oracle/host_route_diagnostics.txt> --case ring_steady|p5_steady --output <create-only.json>`. It fails closed on absent stages/slots and reports the first chronological (position,layer,loop,stage) CRC difference plus wrong slot CRCs. In P2 it cross-checks route indices too; host diagnostics must be compared against same case's guest data.

### ROM builds (HOST-BUILD only)

| Variant | ROM SHA-256 | ROM image bytes | Host oracle |
|---|---|---:|---|
| P2-diag, FP32 quantized router | `bd56dc7416a40ba4336734f539a7a0788c0ffcb937dd1f33a8f95641452a03ae` | 60,997,632 | 4 tokens, **160 stage and 4 route receipts** |
| P1-diag, synthetic router | `111824ba4b33160024c95ec97f5e3129c48ac3c95a3c2b7fa34beae1c787bf45` | 60,997,632 | 4 tokens, **160 stage receipts** |

Private P2 build `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/build_p2_diag_v3/g5l2`; P1 `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/build_p1_diag_v3/g5l2`. Both HOST-BUILD expected JSONs include a byte-identical four-token ring/p5 oracle; all build and hotset/I-cache checks PASS. JSON receipt `docs/research_notes/2026-10-22_a2_p2_diag_host_build_receipts_v1.json` has full hashes and private raw locators.

**Tests:** 43 host tests PASS, including diagnostic builder opt-in tests, comparator's first-mismatch and bank corruption regression, router -O0/-O2 bit-exactness, existing R3/R5-related host tests. No console was accessed. Diagnostic CRC collection reads ~27.57 MB of uncached RDRAM across two timed tokens and perturbs CPU/PI interleaving and timing; **do not use diag ROM timings for frozen P2 SIM comparisons**, and treat changed failure behavior as evidence, not definitive proof about undisturbed production.

## Source inspection: possible causes

- The guest `map_stream_layer` maps expert codes/scales as pointers for the RSP; it does not perform a CPU GEMV on the expert weights. The missing D-cache invalidation for the expert region is not obviously a CPU-consumer hazard. However the RSP observes physical RDRAM, making its actual record CRC worth checking independently.
- `p5_pi_isr` delegates to `w7_chain_isr` and does not visibly use the FPU itself. The *installed* libdragon `interrupt.o` assembly has its ordinary IRQ path clearing COP1 enable while dispatching callbacks, and an exceptional FPU save path plus FCSR restoration. This did **not** reveal a proven FPU-register-clobber cause, and says nothing conclusive about DMA/interleaving.
- Extra FP32 router resident `.bss` is about 204,800 bytes. The existing high-water accounts for static+heap, but a fixed DMA address or ring reuse collision cannot be ruled out from this inspection alone. No code-level cause is sufficiently established to ship a fix.

## Physical next step (owner-operated)

For each diag ROM preserve complete log, strict result, and failed evidence. Prefer checking `ring_steady` and `p5_steady` paired from the same upload, then compare the earliest stage CRC across P2/host and P1/host, and KSEG1 source/expected CRC per layer. A ring PASS plus P5 FAIL would support IRQ/interleave as the differentiator **only in this instrumented build**. A matching physical slot CRC with mismatched model-state x suggests compute/state/RSP issues. Do not refit frozen simulations based on this diagnostic timing.
