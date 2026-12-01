# UNCLEAN J4 KD1996 release reconciliation preparation

The running KD supervisor uses the all-GPU-process release check. Do not alter or interrupt it. If it exits without a release error, retain its normal receipt and use the normal gate; do not reconcile speculatively.

If it exits with the known desktop-process release error, retain the original exit receipt unchanged and record its SHA-256. Verify the receipt identifies holder `SCO-339-J4-KD1996-GPU1-20261102-V3`, GPU UUID `GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9`, successful completion and final checkpoint. Hash the checkpoint by streaming, and record the result. Confirm the exact holder still owns the canonical lease and that the supervisor and child PIDs from the active receipt have exited; check for surviving descendants and other work. Verify GPU identity, utilization and memory, and classify the complete GPU process list using the pinned `j4_release_guard_v1.py` (SHA-256 `e9a2bc6673462c28fb812a8a1b726ccdccaf7449c5859a835582affb1efdfd55`). Unknown, malformed or active job processes block reconciliation. The classifier alone does not prove a process tree has exited.

Only after those checks, use the canonical lease operation's exact-holder compare-and-swap. Save the pre-update lease and a separate reconciliation receipt containing the original exit hash, observed process and GPU evidence, checkpoint hash, exact holder, UTC time and lease readback hash. Never rewrite the original failure receipt or clear another holder's lease. Verify the resulting lease readback before fresh admission for any subsequent job.

The running supervisor does not contain the classifier. Any future supervisor integration needs source pinning and tests for desktop-only acceptance, active child and unknown process rejection, malformed records and race-sensitive process exit checks before use; no such integration is claimed here.

Residuals: 178 train / 4 validation legacy hits unresolved; 297 train / 2 selection lexical exclusions lack independent disposition; semantic, near-duplicate, source-family and all-turn overlap audits incomplete.
