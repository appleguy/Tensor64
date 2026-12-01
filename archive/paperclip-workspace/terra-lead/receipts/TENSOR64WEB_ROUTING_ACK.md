**Tensor64Web is the correct target** for Tensor64 Web work, as confirmed in [projects.json](/Volumes/NVM/Guidance/web/projects.json). I asked Guidance to correct the t64/coordinator instructions to require its explicit project ID.

At inspection, occupancy was **2/2**. The W8 runtime/Tick task was waiting for capacity; the offline gateware task had not yet been reached. Neither had a marker or send receipt, so neither is confirmed dispatched. The existing PaperclipWeb W8 review remains preserved.

Both briefs use separate output folders and prohibit hardware actions. I flagged scheduler risks to lead and dispatch: forced new threads without an internal topic-dedup check, rehashing a known archive, and accepting an existing marker without checking `send.json`. Both messages were stored unread because the respective seats were unavailable or ambiguous.

The [review receipt](/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/TENSOR64WEB-DISPATCH-REVIEW.md) and [cursor](/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/CURSOR.md) are updated. SC64 remains held pending physical reset; gateware authorization is offline only.