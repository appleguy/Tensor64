# Research cursor

Current frontier: pass 4; row-residency remains conditionally viable but not adopted; exact packer-owned LBA and physical row+Engram endpoint remain actionable unknowns. M1 queue64 is pending/not sent; M2 not fired.

Pass 1: first-pass topic coverage and M1 brief setup. Pass 2: deepened API/command/cache contract, compared four row-storage layouts, calculated complete counterfactual 24k/32k image-space deltas, and advanced conditional feasibility from purely negative framing to viable-but-unproven. New evidence does change conclusion, so saturation is not claimed.

Discovery rounds this pass: R2, R3, R4, five distinct queries each; all exact queries and search leads are logged at the end of `SYNTHESIS.md`. Three rounds did not discover another relevant N64 runtime implementation; R4 surfaced one USB GUI wrapper excluded as irrelevant to on-console reads. This is not the final saturation sequence: topic deepening remains in progress and conclusion changed in pass 2.

Actual primary-source opens this pass: current SC64 protocol docs and memory map; pinned SC64 `sc64.c`, controller `cfg.c` and `sd.c`; pinned libdragon `cart.c`, `cart.h`, `n64sys.c`; libdragon DMA/cache API docs; Nintendo `osPiRawStartDma` reference; whole-image shape outputs and existing G3 runtime/tests/ABI read-only. SOURCES.tsv contains 10 normalized URL identities actually opened (repeat opens counted once); search-result snippets are excluded. Local corpus primary source paths and inspected Tensor64 files are separately identified in synthesis.

## Topic status
- Exact API/DMA/cache/alignment/ownership: deep — synchronous SC64 SD helper, controller copy to cart memory, libcart PI+cache stage, alignment paths source-inspected; actual device mapping and ninth-read timing unknown.
- LBA allocation/bank integrity: first-pass — existing solver validates Engram extents/hash; input-row sidecar allocation/build rule and filesystem extent publication still need a concrete safe packing prescription.
- Blocking/asynchronous lifecycle/Engram coexistence: deep in source and production scheduler — current wrappers and G3 hold policy serialize; physical contention/possible firmware-specific overlap remains unknown.
- Worst-case movement/RDRAM buffers: first-pass — sector granularity and scratch estimates computed; exact allocator lifetime/fragmentation and safe cache eviction remain unknown.
- Next-token dependency/prefetch: first-pass — next token ID is unavailable before decode; only speculation over multiple candidate IDs can prefetch; no useful hit-rate evidence.
- Alternatives/negative cases at 24k/32k: deep shape-only counters and row packing alternatives recorded; complete rebuilt image/runtime fit remains unknown.
- Integration decision/experiment: first-pass — conditionally viable, preserve fallback; need physical ninth/random/boundary comparison and packer/runtime adoption decision.

## Milestones
- M1: t64 queue slot 64 is pending and not sent; no M1 firing claim.
- M1 Beads comment: t-train.8.11; lead INBOX has a pending-admission note, not an M1-fired claim.
- M2 not queued; GOAL stopping rule not met.

## Pass 3 recovery update

Canonical research files recovered from AO common repo commit `5c19cfb3c1bcd3f50312f1e46f28d8315d8e78aa` (parent `42f06d17deb2e25e171122e4c2d662354dd77041`); see `RECOVERY.md`. Corrected raw 272-byte PI-DMA-length claim and separated dense-stream phase (16/32) from reset 15-row groups (7/15). No new external sources opened in this recovery pass. Next: resolve exact allocator/manifest LBA ownership and RDRAM/cache lifetimes; physical ninth-read/contention remains a hardware-only gate.


## Pass 4 — source-backed service and unresolved physical gate

- Current public libcart path is sync/serial by construction; separate raw SD->BRAM API path is physically shown to overlap a 64-KiB SDRAM PI stream (0.211-ms exposed of 0.834-ms SD, ~0.0005% DMA change; synthetic 8-read token saves 5.41-5.44 ms). Not evidence for input-row runtime or present Engram runtime.
- C reader contract: sync callback; one 512-byte sector/token; borrowed 512-byte stage; timeout backend must stop all DMA before return; no async cancellation/cache/transport. 896 text, 64-byte local stack frame, stage and callback excluded.
- LBA contract is enforceable bounds+disjointness only after packer-owned allocation exists; manifest bounds do not prove filesystem allocation. Existing post-Engram start is hypothetical only.
- Actionable unknown: physical ninth row read integrated with eight Engram reads under random/cold and repeated/warm IDs, BRAM overlap and RDRAM copy; current bank bytes and LBA interval immutable.
- M1 queue64 remains pending/not sent; M2 not fired.
