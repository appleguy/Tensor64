# Independent audit: t64.training run delays

## Scope

I read `docs/research_notes/t64-training/seat-delay-incident.md` as the primary account, the active Lightning teacher-quant slice contract and progress record, and the bodies plus append-only transitions for the four assigned queue rows. This is a process audit. I did not access WRX, launch a run, inspect private model inputs, or change the incident report or experiment code.

## Verified facts

- **WRX stop gates were real and correctly respected.** The Lightning run row records owner authorization for GPU0/1 and a reachable idle Windows route. At 18:25Z it records an explicit WRX reboot window, no active Tensor64 process, and a hold on GPU work until `wrx-lead` clearance. The later LFM comparison row was blocked pending WRX clearance; its blocker resolved at 02:17Z and the row auto-unparked. The incident report's exact 19:11Z all-clear is not separately recorded in the four histories checked, so that timestamp remains the author's account. The hold itself is independently visible in the run-row history.
- **The storage path created friction, with a usable scratch alternative.** The run row records a failed NVM log redirection at 18:25Z and an owner-approved transient E:/F: scratch exception at 19:25Z. At 20:00Z it records a failed converter attempt due to a nonexistent subdirectory and then a corrected E: attempt. The first flat synthetic fit/speed result appears at 20:20Z. A later NVM canary still failed because the SMB and SSHFS N: mappings conflicted. The report's admission that insisting on durable NVM output delayed the first useful build is plausible; the record does not establish that the full 35-minute interval between scratch approval and the corrected converter launch was idle, and it includes a documented path error.
- **The GPU numbers are HOST synthetic throughput only.** The queue records synthetic bench inputs, three repetitions and no Stage A quality result. `PROGRESS.md` likewise says the available rates do not establish teacher fidelity or batched teacher-forced cache throughput. At 02:46Z the row identifies the missing exact Stage A metric path; at 02:56Z it records the route audit; at 03:03Z it records the token-ID request pack, not a completed score. The slice requires bits per byte and per-window KL on the 64-document, 1,024-byte panel. No such BPB/KL result is present in the reviewed record. Tokenizer alignment and selected-token occurrence coverage are tokenizer-only measures; they establish neither teacher quality nor leakage clearance.
- **The Dory continuation repeatedly woke without clearing its dependency.** Its queue history has 15 blocked continuation arms and 10 timer wake firings from 20:50Z through 03:15Z. Each still waited on Mac heavy-model/Dory admission. The owner canceled Dory at 03:24Z; the Lightning tokenizer parent then resumed with an explicit Lightning-only scope. This confirms the report's account that Dory remained an external gate and the repeated timer loop did not advance the work.
- **The mixed tokenizer decision memo belonged to `t64-lead`.** Its queue row was addressed to the lead, and its web attempt failed before submission. The owner canceled the Dory experiment while preserving the Lightning decision memo; the row then closed under the lead. This is not a training-seat GPU delay.

## Assessment

The incident report is substantially consistent with the queue record. The WRX stop/clearance periods should remain treated as external holds, not as training-seat delay. The actionable delay is the sequence after an authorized scratch path existed: the first usable synthetic result came only after a failed converter-path attempt and a corrected build. The seat's own attribution to waiting for NVM is credible, but the histories cannot quantify how much of that interval was avoidable.

The clearest avoidable failure was allowing a Dory-only prerequisite to hold the Lightning tokenizer parent for hours. The Mac admission constraint was real; continuing to arm timers while the same prerequisite remained false was not useful. The second was expanding a custom scorer, aggregator and supervisor before demonstrating one end-to-end Stage A window. As of the last recorded run-row update, a request pack existed but the required BPB/KL result did not. This is a sequencing failure, not evidence that the scorer itself is wrong.

There is also a recorded 22-minute gap between the main Lightning row's 02:17Z auto-unpark and its 02:39Z claim. The queue shows the gap but not what the seat was doing; I do not assign it as avoidable without that evidence.

## Practical corrections

- Keep a real WRX stop as a hard hold. Once clearance arrives, re-check owned urgent work and resume the authorized candidate promptly.
- When NVM is unavailable but a bounded local scratch path is approved, build and run there, then copy results to NVM and verify hashes. Validate the converter path with a small preflight before starting a long conversion.
- For a new quality metric, timebox a vertical slice: one exact 1,024-byte request, one BF16 reference and one quant candidate, with BPB and per-window KL emitted and checked against the contract. Only after that succeeds should the run expand to the 64-document panel or the scorer acquire aggregation and supervision layers.
- Keep the Lightning objective actionable when an optional proxy is blocked. Put Dory-only work in a separate child row and wake it on a real admission/status change; do not repeatedly re-arm a timer while the Mac gate is unchanged. If the owner cancels the proxy, record it as unavailable and continue Lightning-only work.
- Preserve evidence labels: synthetic benchmark rates stay `HOST`; tokenizer occurrence and alignment stay tokenizer-only; Stage A quality and leakage status remain open until their own receipts exist.

## Evidence limits

Queue transitions verify durable status changes and recorded notes, not every foreground action. The first-person incident report supplies the author's explanation of some gaps; neither the queue nor this audit proves that the seat was idle during unrecorded periods. No Stage A quality, quality-per-token, or leakage-clearance claim is made here.
