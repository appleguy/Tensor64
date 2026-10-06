# Per-turn request context reconstruction

The harness did not persist each serialized HTTP request body verbatim. It did persist the original task prompt and every assistant/tool event needed to reconstruct the conversational context deterministically.

Each model turn consisted of:

1. the harness-generated system/tool policy from `raw/lean-readonly-audit.py`;
2. the exact task text in `raw/original-task-prompt.txt`;
3. all prior assistant messages and tool results from `raw/audit.jsonl`.

Therefore `raw/audit.jsonl` plus the two harness source files are the canonical evidence for reconstructing turn requests. The request markers below record the message count actually submitted.

- Turn 1: message_count=2
- Turn 2: message_count=5
- Turn 3: message_count=8
- Turn 4: message_count=11
- Turn 5: message_count=14
- Turn 6: message_count=17
- Turn 7: message_count=20
- Turn 8: message_count=23
- Turn 9: message_count=26
