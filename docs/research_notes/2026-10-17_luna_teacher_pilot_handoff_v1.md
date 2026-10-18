# Handoff: Luna as teacher - pilot (owner-chosen, run after Codex budget resets ~19:06 PDT and after the Mac reboot)

You are acting as the TEACHER model yourself. Write every answer with your own reasoning; do not call other models,
do not write a program that templates or generates answers, do not copy reference text verbatim.

Inputs (Tensor64-Private, not Git): `/Volumes/NVM/Tensor64-Private/working/teacher-pilots/luna-v1/`
- `pilot50_request.jsonl` - 50 requests (30 formatting-constraint prompts, 20 short factual questions).
- `condense200_request.jsonl` - 200 requests: rewrite a long reference answer as a complete answer of at most 60 words.
Each line: `{id, role, messages:[system,user], max_tokens, ...}`. Follow the system message exactly (it sets length,
style and honesty rules). Plain, simple English: short sentences and common words (the student is a tiny model).

Output in the same folder: `pilot50_response.jsonl` and `condense200_response.jsonl`, one line per request:
`{"id": ..., "ok": true, "text": "<the answer only>", "request_sha256": "<sha256 of the exact request line bytes>"}`.
Work in chunks of 25 requests: read them, write the 25 answers, append them, continue. Every id exactly once.
When done, validate: line counts 50 and 200, unique ids equal the request ids, no empty text; write `receipt.json`
with counts, start/end UTC, model `gpt-6-luna`, effort `xhigh`. Do not commit anything (private data). Stop.
