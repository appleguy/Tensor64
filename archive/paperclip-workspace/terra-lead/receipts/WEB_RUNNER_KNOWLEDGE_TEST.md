**PASS for the bounded, read-only competency check.** The installed guidance includes the Web runner rule, and both live files match the reviewed candidates. No new Web send was tested.

Occupancy reported **2/2 unresolved**. The existing W8 ROM review’s marker and `send.json` both show Extra High, `sent=true`, and the same [PaperclipWeb thread](https://chatgpt.com/g/g-p-6aeae2c708f88191a40dbe10a0cdd678-paperclipweb/c/6b021ea9-35d4-83e8-bfac-48d54b12e658). That proves submission, not final completion.

After verifying a free slot, project membership, topic deduplication, ownership and the existing thread, a future send would use:

```sh
/Volumes/NVM/AI/Ops/bin/chatgpt-beta-run send \
  --prompt-file "$PROMPT" --marker "$NEW_MARKER" \
  --reply-to tensor64-lead --url "$VERIFIED_URL" \
  --effort 'Extra High' > "$SEND_JSON" 2>&1
```

Settlement requires an exact-stem receipt bound to the verified final conversation archive, or an explicit non-success settlement. An uncertain send must be investigated before retrying; its marker must never be reused or deleted.

My earlier Agent Mail to the Web role was **not a runner dispatch**. I asked dispatch-oversight to identify the binding owner, fix the verified thread binding and reconcile the unread delivery without duplicate prompts; the request is stored unread. Gateware b-7bk.16.1 remains deferred, and the old W6 turn is superseded.

The [competency result](/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/WEB-RUNNER-COMPETENCY.md) and [cursor](/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/CURSOR.md) are updated. No physical W8 ROM execution is claimed; SC64 power/reset confirmation remains pending.