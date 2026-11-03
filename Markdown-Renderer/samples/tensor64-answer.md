# Tensor64 status: N64 storage checkpoint

The last console run reached **storage bring-up** but not the model load. Two of the four NAND packages answered, then the controller stalled during `read_id`. This answer summarises what changed, what did not, and the next safe step.

## What the run measured

- Boot reached `IPL3` and the `PI` DMA self-test passed at the stock clock.
- 2 of 4 NAND packages responded; the other two returned `0xFF` continuously.
- The model never started, so the answer is **not** a model-quality result.
- Wall time to failure: 41 s, including 6 s of ROM readback.

> Treat this as an *infrastructure* finding, not a *Tensor64 capability* finding. Nothing here changes a quality number.

## Reproduction on the host

1. Build the probe ROM from the pinned source tree.
2. Copy the ROM to the cartridge and read it back (SHA-256 must match).
3. Run the storage checkpoint with the model weight bank left unmapped.

```c
/* storage checkpoint: identity only, no weight bank touching */
static int probe_nand(void) {
    for (int pkg = 0; pkg < 4; pkg++)
        if (nand_read_id(pkg) == NAND_ID_NONE) return -1;
    return 0;
}
```

## Where each number came from

| Layer | Observed | Evidence |
| :--- | :--- | :--- |
| CPU / IPL3 | reached | console log |
| PI DMA | pass | timer capture |
| NAND packages | 2 of 4 | read_id trace |
| Model | not started | no host heartbeat |
| Data integrity | unchanged | ROM readback match |

## Open questions and next actions

- [x] Confirm the ROM readback hash before the next attempt.
- [ ] Re-seat the two silent packages, nothing else.
- [ ] Re-run identity only; keep the weight bank unmapped.
- [ ] If a package still reads `0xFF`, stop and escalate to Board.

Reference note: the shared lock procedure and the ROM readback rule are recorded in the run ledger and mirrored at `docs/research_notes/t64-training/LOG.md`; the upstream discussion lives at https://github.com/kirikunix/tensor64-docs/tree/main/notes/storage-checkpoint-and-package-identity which is a long link on purpose to see how wrapping behaves. One deliberately unbreakable token follows: NAND_PACKAGE_IDENTITY_PROBE_WITHOUT_WEIGHT_BANK_MAPPING.

Final line with “smart quotes”, an ellipsis…, a dash — and arrows → ✓.
