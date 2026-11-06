# kvslot

Slot-level KV-cache save/restore and OpenCode session interrupt tooling for
the SCO-675 pausable/resumable Qwen pool (WRX80, llama.cpp b12086).

Standalone Go module (no dependencies, go 1.22+). Two builds are used:

- **darwin** (Mac): `interrupt` / `state` against the local OpenCode API
  (127.0.0.1:19404), which has no direct route to the llama servers.
- **windows** (WRX80): all llama-server subcommands, run directly on the box
  (no Mac tunnel exists to 19127/19128).

## Subcommands

```
kvslot slots     --server URL
                 dump GET /slots (evidence capture)

kvslot probe     --server URL --slot N --label L --tokens N
                 [--task long|short] [--stream-stop 8] [--max-gen 2000]
                 [--ctx 102400] [--wait-free 300s]
                 pause/resume acceptance: fill the pinned slot, abort the
                 generation after --stream-stop tokens, resend the identical
                 prompt non-streaming with max_tokens=1, and measure
                 timings.prompt_n. Pass: processed < 5% of slot ctx.
                 Exit 2 on fail.

kvslot fill      same flags as probe (no resume half)
                 first half of a save/restore cycle: fill + abort only

kvslot resume    --server URL --slot N --label L --tokens N
                 [--task long|short] [--ctx 102400]
                 second half: resend the label's prompt into a (restored)
                 slot and measure re-prefill. Pass: processed < 10% of the
                 prompt tokens. Exit 2 on fail.

kvslot save      --server URL --slot N --filename NAME
                 POST /slots/N?action=save with body {"filename":NAME}
                 (501 = server lacks --slot-save-path)

kvslot restore   --server URL --slot N --filename NAME
                 POST /slots/N?action=restore with body {"filename":NAME}

kvslot interrupt --opencode URL --password-file PATH --session ID
                 [--card C --slot N] [--state FILE] [--note TEXT]
                 POST /api/session/ID/interrupt, then record the
                 session -> (model, card, slot) mapping in the state file

kvslot state     --state FILE [--session ID]
                 show recorded mappings
```

## Deterministic prompts

`BuildPrompt(label, tokens)` is a pure function of its inputs: the same
(label, tokens) always yields the same bytes, so a resume or
restore-resend request hits the prefix KV of the original fill request.
`--task long` appends a 5000-word story instruction so the fill generation
runs long enough for the abort to land mid-generation (a true interrupt,
not a natural EOS).

## Measured fields

- `timings.prompt_n` — tokens actually (re)prefilled by this request.
- `timings.cache_n` — tokens served from the slot's existing KV.
- Slot snapshot (`/slots`) fields `n_prompt_tokens_processed` /
  `n_prompt_tokens_cache` are the fallback when timings are absent.

## Acceptance (SCO-675)

| Mode | Threshold |
|------|-----------|
| pause/resume (`probe`) | resumed `prompt_n` < 5% of slot context (102400 → < 5120) |
| save→restart→restore (`resume`) | first resumed `prompt_n` < 10% of prompt tokens |

Both must be demonstrated on both cards (19127 = 3090, 19128 = 4090).

## Notes

- b12086 parses the slot-action request body as JSON and reads the
  filename from the body (not the query): an empty body returns 400
  parse error and a body without a filename key returns 400 out_of_range.

- `id_slot` pins the slot so acceptance runs are deterministic regardless of
  qwenpool stickiness (which is card-level only).
- Abort = client disconnect after N streamed tokens; llama.cpp aborts the
  slot's generation server-side on disconnect.
- Slot save/restore requires the server to be started with
  `--slot-save-path E:\z-kvcache\qwen` (both Qwen cmds in the llama-swap
  config since 2026-11-04); llama-swap reads its config only at startup.
