# cache_sentinel

Prefix-cache sentinel, log mode (owner ask A3). Reads MTPLX `request-log-*.jsonl`, and for each session compares `cached_tokens`
with what should have been reused (the previous request's `prompt_tokens`, or `-bootstrap-tokens` on a first request). Prints one
JSON event per miss (OpenTelemetry GenAI attribute names `gen_ai.usage.input_tokens` / `gen_ai.usage.cache_read.input_tokens`) and a
summary on stderr. A prompt that shrinks by more than `-shrink-tol` is a context rewrite, and a cold request whose `reread.history_matched_tokens` is at most `-new-prompt-max` (default 200, i.e. only the chat-template header) is a new prompt such as OpenCode compaction; neither is a miss. Without the host `reread` field a length heuristic over-flags compaction (learned 12:4x), so prefer logs that carry it.

    go test ./... && go build -o /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/cache_sentinel .
    cache_sentinel -session ses_xxx ~/.mtplx/logs/request-log-18228.jsonl      # events on stdout, summary on stderr
    cache_sentinel -fail -bootstrap-tokens 8192 LOG...                           # exit 2 if any miss

Language: Go, stdlib only (zkit was not found on this checkout; move the JSONL scanner there when it lands). Python avoided per code-lang.
Spec and findings: docs/research_notes/2026-10-23_prefix_cache_plan_v1.md. Not yet done: Colibri mode (no `cached_tokens` field),
live proxy mode, alert delivery to the owning Lead.
