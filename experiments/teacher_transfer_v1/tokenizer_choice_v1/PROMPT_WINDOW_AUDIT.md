# First-answer prompt window audit

On the pinned 1,107-row panel, the P1 16K and refit 12K tokenizers each
produce three clipped prompts under the current `score_row` context geometry.
For rows 108, 345 and 797, the reconstructed visible prompt suffixes differ:
respectively 1,182 vs 1,143, 607 vs 557, and 502 vs 472 UTF-8 bytes. All
other reconstructed suffixes match; both full prompts and every suffix
round-tripped against the original input. This includes the two tokens given
as `left_ctx`. Thus equal clipping flags do not mean equal text context.

This is a current-tokenizer reconstruction for the **first answer token**,
not an authenticated historical execution, full-sequence window comparison,
or model-quality decision. Subsequent answer windows move as scoring advances.
The existing reported BPB and its two-seed conditional bootstrap are unchanged.

Reproduce from the repository root, using the pinned private inputs:

```sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning16k-tokenizer/bin/python \
  experiments/teacher_transfer_v1/tokenizer_choice_v1/audit_prompt_windows.py \
  /Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v2/lockbox.jsonl \
  experiments/g2b_tokenizer/p1_v1/tokenizer.json \
  /Volumes/Vault/Agentic/Tensor64/working/tokenizer_control_v1/refit-v3/bpe-12288/tokenizer.json
```

The script verifies all three SHA-256 pins before reading and reports row
indices and byte lengths, not panel text. It refuses non-roundtripping input.
The installed tokenizer version was 0.23.3. The original scoring environment
and exact execution remain unverified.
