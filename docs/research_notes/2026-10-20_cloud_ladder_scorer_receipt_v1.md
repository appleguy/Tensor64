# Receipt: Pre-registered Cloud Capacity Ladder Scorer (2026-10-20)

## Summary of Built Artifacts

This task freezes the evaluation and scoring logic for the six-arm RunPod cloud capacity ladder (Stage 2) in Git **before** any arm results land:

1. **`codesign/tools/score_cloud_ladder_v1.py`**:
   - Standard library only (`argparse`, `json`, `math`, `pathlib`, `sys`, `typing`).
   - Implements CLI: `python3 codesign/tools/score_cloud_ladder_v1.py [--root DIR] [--spec PATH] [--val-bytes N] [--json-out FILE]`.
   - Default root: `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder/results`.
   - Default spec: `experiments/cloud_probe/capacity_ladder_v1.json`.
   - Parses arm metadata, `--steps`, batch size, grad accum, seq len, and expected token counts dynamically from spec argv rather than hard-coding.
   - Evaluates arm statuses: `MISSING`, `INCOMPLETE`, `INVALID`, or `VALID`.
   - Implements frozen gates:
     - **Completeness gate**: Verifies presence of record at final step with `val_nll_fineweb`, and exact match of `tokens_seen` to expected token budget (`steps * batch * grad_accum * seq_len`).
     - **Finite gate**: Validates all `loss`, `grad_norm`, and `val_nll_*` values are finite numbers (rejects `NaN`, `Infinity`, and `null`). Catches malformed JSON lines with 1-based line number.
     - **Train-loss gate**: Measures mean loss over final 500 steps (`step > final - 500`). Compares candidate tail against control tail average (`X0_tail`). If candidate is > 0.30 behind -> `INVALID("train loss behind X0 by D")`. If > 0.30 ahead -> `VALID` + `WARN("train loss ahead of X0 by D: memorisation check")`. Controls are not gated against themselves.
     - **MoE routing gate**: For arms with MoE enabled (`use_moe` in config or records), verifies presence of `moe_*` telemetry (fails if missing). Evaluates mean `moe_entropy_mean >= 0.50` and mean `moe_overflow_mean <= 0.25` over records with `step >= 0.8 * final`. Rejection causes `INVALID("routing collapsed")`. Notes diagnostic boundary for dense-gap router faults.
     - **Noise floor**: Requires both `X0_ctrl_s1996` and `X0_ctrl_s1997` to be `VALID`; otherwise prints `FLOOR UNAVAILABLE` and withholds lift verdicts. Computes seed spread `s = |NLL_96 - NLL_97|` and threshold `f = max(2s, 0.0057)`.
     - **Lift rule**: Delta `delta = NLL(arm) - mean(NLL X0 pair)`. LIFT iff `delta <= -f`. Evaluates paired delta vs `X0_ctrl_s1996` across validation steps (1240, 2480, 3720, 4959) and identifies trend (`gap grows` vs `gap closes`).
     - **Bits per byte (bpb)**: When `--val-bytes` is provided, calculates `bpb = (NLL / ln 2) * (val_tokens / val_bytes)` with `val_tokens = 8,192 * 256 = 2,097,152`.
     - **N64 physical reading**: Incorporates reference hardware latency figures (`+9.73 ms` for C1, `+34.7 ms` for C2, `+128.72 ms` for C3, `+65.12 ms` for C4). Ranks lifting arms by `gain/ms = (-delta) / max(extra_ms, 1.0)`. If no arm lifts, prints fallback: `"keep the L255 scale; spend on data / teacher"`.

2. **`codesign/tools/test_score_cloud_ladder_v1.py`**:
   - Comprehensive test suite on synthetic fixtures covering requirements (a) through (k).

## Unit Test Execution

Executed using host Python on Mac Pro (`/opt/anaconda3/bin/python3 -m unittest -v codesign.tools.test_score_cloud_ladder_v1`):

```text
test_a_lift_rule_positive (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_a_lift_rule_positive) ... ok
test_b_no_lift (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_b_no_lift) ... ok
test_c_large_seed_spread_scales_floor (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_c_large_seed_spread_scales_floor) ... ok
test_d_nan_loss_is_invalid_not_no_lift (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_d_nan_loss_is_invalid_not_no_lift) ... ok
test_e_incomplete_run (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_e_incomplete_run) ... ok
test_f_moe_routing_gates (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_f_moe_routing_gates) ... ok
test_g_train_loss_gate (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_g_train_loss_gate) ... ok
test_h_control_missing_disables_floor (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_h_control_missing_disables_floor) ... ok
test_i_token_count_mismatch (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_i_token_count_mismatch) ... ok
test_j_ranking_of_lifting_arms (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_j_ranking_of_lifting_arms) ... ok
test_k_running_against_real_default_root (codesign.tools.test_score_cloud_ladder_v1.TestScoreCloudLadderV1.test_k_running_against_real_default_root) ... ok

----------------------------------------------------------------------
Ran 11 tests in 0.055s

OK
```

`git diff --check` passed with 0 errors.

## Record Format Audit (`experiments/cloud_probe/train_t64cs.py`)

A read-only audit of `experiments/cloud_probe/train_t64cs.py` lines 386-402 and 890-955 was performed to confirm the output structure of `progress.jsonl`:
- **Periodic train logging** (lines 902-916): Logged when `done % args.log_every == 0`. Record carries `step`, `loss`, `grad_norm`, `tokens_seen`, `qat`, and `model.last_stats` (which includes `moe_entropy_mean`, `moe_entropy_min`, `moe_overflow_mean`, `moe_consec_reuse` when MoE telemetry is enabled).
- **Validation evaluation** (lines 386-402, 917-919): Evaluated when `done % args.val_every == 0 or done == args.steps`. Adds `val_nll_fineweb` to the record. At steps 1240, 2480, and 3720, `done` is an exact multiple of both `log_every` (10) and `val_every` (1240), so the validation record merges cleanly with the train log record.
- **Final step** (step 4959): 4959 is not divisible by 10, but line 917 triggers on `done == args.steps`, initializing `rec = rec or {"step": done, "tokens_seen": tokens_seen}` and appending `val_nll_fineweb`.
- **Stdout metrics**: Trainer also emits separate `step_timing` metric lines to stdout (lines 894-897); however, these are not written to `progress.jsonl` (only `rec` is written to `log_f`).
- **Conclusion**: The record structure matches the task description exactly with no conflicting schema differences.

## Sample Report Output (from Test j Fixture)

Below is the verbatim Markdown output rendered by the scorer on the synthetic fixture from test (j), featuring controls, two lifting arms (C1 and C4 with identical NLL gain but differing N64 costs), and optional bits-per-byte reporting:

```markdown
# Cloud Capacity Ladder Score Report
- **Results root:** `/var/folders/6l/9nl1t3hn39j5wcpkwlrp6xw00000gn/T/tmp7xq594wx`
- **Spec:** `/Volumes/NVM/AI Coding Projects/Tensor64/experiments/cloud_probe/capacity_ladder_v1.json`

## (1) Noise Floor
- **X0_ctrl_s1996 NLL:** `3.0000`
- **X0_ctrl_s1997 NLL:** `3.0000`
- **Seed spread s:** `|3.0000 - 3.0000| = 0.0000`
- **Frozen floor threshold f:** `max(2s, 0.0057) = 0.0057` nats/token
- **Control Mean NLL:** `3.0000`

## (2) Arm Results
| Arm | Status | Final NLL | Delta vs X0 | Paired vs s1996 (1240 / 2480 / 3720 / 4959) | Trend | Verdict |
|---|---|---:|---:|---|---|---|
| X0_ctrl_s1996 | VALID | 3.0000 | - | - | - | - |
| X0_ctrl_s1997 | VALID | 3.0000 | - | - | - | - |
| C1_engram12x | VALID | 2.9800 | -0.0200 | -0.1000 / -0.0500 / -0.0500 / -0.0200 | gap closes | LIFT |
| C2_moe32x512 | VALID | 2.9980 | -0.0020 | -0.0800 / -0.0400 / -0.0300 / -0.0020 | gap closes | NO LIFT |
| C3_pingpong2x2 | VALID | 3.0100 | +0.0100 | +0.0200 / +0.0400 / +0.0300 / +0.0100 | gap grows | NO LIFT |
| C4_ffn1344 | VALID | 2.9800 | -0.0200 | -0.1000 / -0.0500 / -0.0500 / -0.0200 | gap closes | LIFT |

## (3) MoE Routing Telemetry
### C2_moe32x512
- **Dispatch mode:** `static`
- **Router entropy (tail mean / min):** `0.9500` / `0.9000` (gate >= 0.5)
- **Router overflow (tail mean):** `0.0400` (gate <= 0.25)
- **Consecutive expert reuse (tail mean):** `0.5000`
> *Note: A near-uniform router with the dense-gap symptom (entropy ~0.98, loss far above control) is caught by gate 3 (train-loss gate), because entropy alone is not diagnostic.*

## (4) Bits Per Byte (bpb)
- Formula: `bpb = (NLL / ln 2) * (val_tokens / val_bytes)`
- Parameters: `val_tokens = 2,097,152`, `val_bytes = 4,200,000`, `factor = 0.720369`
- `X0_ctrl_s1996`: `2.1611` bpb
- `X0_ctrl_s1997`: `2.1611` bpb
- `C1_engram12x`: `2.1467` bpb
- `C2_moe32x512`: `2.1597` bpb
- `C3_pingpong2x2`: `2.1683` bpb
- `C4_ffn1344`: `2.1467` bpb

## (5) N64 Physical Reading & Ranking
Lifting candidates ranked by gain per N64 millisecond (`gain/ms = (-delta) / max(extra_ms, 1.0)`):

| Rank | Arm | NLL Gain (-delta) | N64 Cost vs Control | Gain / ms |
|---:|---|---:|---|---:|
| 1 | C1_engram12x | `+0.0200` nats | +9.73 ms (MEASURED-PHYS ROM A, 440.05 vs ctrl 430.32) | `0.002055` |
| 2 | C4_ffn1344 | `+0.0200` nats | +65.12 ms (MEASURED-PHYS ROM A, 495.44 vs 430.32) | `0.000307` |
```

## Review (t64-codesign, 2026-10-20 18:4x PDT; before any ladder result landed)

Worker: agy-flash (Gemini 3.8 Flash, zd 20261020-182825-d24f, routed by `zd send --auto bounded-code`). Commit a8fbe92 implemented
rules 1-8 and tests (a)-(k) as written, and all 11 tests passed. An independent review (8 fixture scenarios in the trainer's real record
shape, run through the CLI's JSON; script and fixtures in the t64-codesign scratchpad, not in Git) found three defects. All three are
fixed in the follow-up commit with tests (l)-(n), and each new test fails on a8fbe92 (4 failures, counting subtests) and passes after
the fix:

1. **Exact-boundary lift scored NO LIFT.** Logged NLLs have 4 decimals, so delta = -f exactly is common, and the rule says LIFT iff
   delta <= -f. A bare float compare got 605 of the probed exact-boundary 4-dp cases wrong (e.g. X0 3.0000/3.0010, arm 2.9948:
   delta -0.005699999999999594 > -0.0057). Fix: `LIFT_EPS = 1e-9` (real differences are >= 1e-4). Test (l).
2. **Restarted runs were mixed.** The trainer opens `progress.jsonl` in append mode (`train_t64cs.py:830`), so a rerun in the same save
   dir appends a second run starting again at step 10. a8fbe92 merged both runs, so a NaN in an aborted first attempt would mark the
   real run INVALID. Fix: a step that does not increase starts a new segment; only the last segment is scored, and
   `restart_segments_discarded` is reported in the table (`RESTART: N earlier segment(s) ...`) and in the JSON. A malformed line
   anywhere still makes the arm INVALID. Test (m).
3. **Fallback printed while candidates were unscored.** "No candidate arm lifted ... keep the L255 scale" was printed even when
   candidates were MISSING/INCOMPLETE/INVALID, which reads as "no lift" for arms that were never scored. Fix: the fallback is printed
   only when all four candidates are VALID and none lifts; otherwise "Fallback withheld: N candidate arm(s) unscored (...)". Test (n).

Also: test (k) now skips once real results exist under the default root (it asserts six MISSING arms). The docstring cites the
committed task file. Schema note missed by the receipt: the final record (step 4959) carries `tokens_seen` + `val_nll_fineweb` but no
`loss` (4959 % 10 != 0), so the train tail ends at step 4950. The scorer handles this correctly.
