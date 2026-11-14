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

## Later answer boundaries

The companion `audit_answer_windows.py` reconstructs the scorer's actual
chunk starts and compares the two left-context tokens separately from the
main model input at common, decodable answer-byte boundaries. Both
tokenizers use the scorer's `encode_special_tokens=True` setting; the
first-answer script now uses it too, and its three-row result is unchanged.
Among 38,295 common boundaries in 1,107 rows, 664 reconstructed contexts
differ, including 661 after the first answer boundary, across 15 rows. This
comparison includes the division between the n-gram-only left context and
the main input, so a difference need not mean different concatenated text.
It excludes lossy partial-byte decoding and does not compare non-common token
boundaries; equal rendered text does not imply equal model state across
tokenizers. It reads no model outputs. These counts show why the three-row
first-prompt exclusion above is not a full answer-window sensitivity analysis;
they do not change the original BPB or select a tokenizer.

Use the same three arguments as the first-answer command, replacing the script
with `-m experiments.teacher_transfer_v1.tokenizer_choice_v1.audit_answer_windows`.
The inputs, historical-execution and quality limitations above still apply.

## Exploratory sensitivity

Removing those three original row indices from the retained score JSONs and
recomputing the same prompt bootstrap gives the following 12K-minus-16K BPB:

| Arm | Seed 1996 full / filtered | Seed 1997 full / filtered | Bootstrap 95% full / filtered |
|---|---|---|---|
| Main | 0.010561 / 0.010469 | 0.036608 / 0.036635 | [0.020534, 0.026639] / [0.020477, 0.026652] |
| CE | -0.004681 / -0.004801 | 0.025977 / 0.025977 | [0.005516, 0.015886] / [0.005507, 0.015849] |

The exclusion was chosen after inspecting the data and is a sensitivity
analysis, not a replacement for the original comparison. Both bootstraps are
conditional on the two seeds; they do not establish answer quality or a
tokenizer choice. `window_sensitivity.py` validates the four full input
reports before exclusion and prints their SHA-256 digests. Run it with the
four `answer-bpb.json` files in `p1-1996`, `p1-1997`, `t12-1996`,
`t12-1997` order, using matching flags; their retained directories are under
`/Volumes/NVM/Tensor64-Private/working/tokenizer_control_v1/results/` and
begin `wrx-main-` or `wrx-ce-`, followed by seed and `p1-16k` or `refit-12k`.

An additional post-hoc sensitivity removes all 15 rows flagged at common
decodable boundaries, leaving 1,092 rows. Use the same command with
`--exclude all-reconstructed` (the default `first` retains the original
three-row analysis). Results are 12K minus 16K BPB:

| Arm | Seed 1996 | Seed 1997 | Paired prompt bootstrap 95% |
|---|---:|---:|---|
| Main | 0.010876 | 0.034668 | [0.019707, 0.025800] |
| CE | -0.002573 | 0.024668 | [0.006065, 0.016095] |

This is also selected after the comparison and conditional on only two seeds.
The filtered results do not validate unobserved token boundaries or the
historical scorer invocation and are not a replacement for the full panel.
