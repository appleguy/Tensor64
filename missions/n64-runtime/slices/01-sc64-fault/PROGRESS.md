# Progress — SC64 guest data fault

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

Independent review found evidence for both proof-contract items and attached it through `rig proof add` in `proof/mailbox-contract-review.md`. On the evidence in the contract, slice 02 can open for planning and Tick prediction registration. The proof registry has no selected judge policy and remains `legacy` / pending attribution; this review did not add a `rig proof judge` decision. The readback is PHYS diagnostic, not analyzer-grade. The guest USB completion marker is still absent, but slice 01's mailbox alternative is proven.

Before the first slice 02 console run, commit its Tick prediction, dispatch the run to `t64-n64-runner`, acquire the SC64 session lock, retain a per-run `run.json`, attach strict-verifier output, and score the prediction afterwards. A separate diagnostic confirms upload plus AUX reboot can restart the active guest and boot a changed ROM without a physical RESET; ask for a RESET only if AUX is not acknowledged or the guest fails to start.

## Outcomes

- **Mailbox proof item 1:** The PHYS diagnostic `run.json` records the lock held by `sc64_session` and read-only SRAM/cart-SDRAM downloads. I independently decoded both 192-byte `T64MBOX1` v2 sequence-2 records and recomputed their FNV-1a checksums; both match, and the two tables are identical. The completion marker was absent and the readback followed the bounded diagnostic timeout. Details and private artifact hashes are in [`proof/mailbox-contract-review.md`](proof/mailbox-contract-review.md); raw captures remain under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/`.
- **Owner screen-read proof item 2:** The lead's closed queue row records the owner's read; the private photo hash matches the linked readout note and its visible values. The note and screen explicitly label this `PHYS screen summary, not analyzer-grade`. Mailbox medians differ by at most 0.05 ticks and low/high values by at most 0.07 ticks; equality flags agree, but the values are not identical.
- **Hardware-loop opening:** The separate AUX diagnostic records a sequence-3 ROM boot with zero owner RESET presses. It is PHYS diagnostic evidence, not a registered prediction; slice 02's prediction-before-run contract still applies.
