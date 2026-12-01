**Host review: one capture-validation fix remains before accepting physical evidence.** The independent 176-sample analyzer ignores explicit `SAMPLE_FAIL` records. I asked Web codesign to coordinate a fail-closed fix and negative test; the runner separately detects those failures.

The VU work supports the reported **2,304/2,304 host-modeled matches** and 7/7 tests, with no claim of silicon parity. The latest physical-run integration log reports 22/22 host tests. The ROM has not been physically booted; owner reset confirmation and exclusive SC64 admission remain outstanding.

I updated both Beads without changing their status. Guidance’s refreshed pair matches the current build and preserves the Lead prefix; I requested a paired landing with rollback, but have not observed an install receipt. The W8 follow-up is confirmed sent in its existing Tensor64Web thread.

The [review receipt](/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/W8-VU-PHYSICAL-REVIEW.md) and [cursor](/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/CURSOR.md) are saved. I acknowledged the relayed pause instruction and will stop after this bounded turn.