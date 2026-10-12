# Tensor64 / Ultra: private architecture sweep execution checkpoint

Date: 2026-10-11, training coordinator. **Owner-authorized personal research only**, not release-ready. See owner policy 792cf15. No checkpoint distribution, no public artifacts, no SFT Stage-00 admission, no physical N64, no production tape operations.

## Scope and durable state

- Main commits `673bae9`: nine-arm matched architecture sweep, deterministic manifests + canary/pilot/study phases. `646a144`: configurable, backward-compatible persona evaluation token cap (historic default 96). `6e2fda4`: fail-closed sequential runner and selected MoE pilot by lowest observed expert-drop, balance tie-break.
- Private destination: `/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_v1_20261011/`. Each run has **create-only** output directory, SHA-pinned frozen legacy train-persona bytes, metadata, process exit receipt, `training.log`, `latest.pt`, and `final.pt` on successful completion.
- Existing `data_nr`, baselines and tokenizer left unchanged. The trainer's legacy retro-persona bin is **not** the 100 candidate Ultra SFT records; locked 120-case style and 40-case embodiment evals remain training-forbidden.
- The active guarded series journal is `series_20261011_v1.jsonl` in the private root; parent remote process started as Mac Pro shell process PID **20212** (PID is ephemeral; use the journal/receipts as authority). It runs *sequentially*, verifying source-hash admission, free memory >=35%, no other T64-CS trainer, and preexisting-output prohibition before each arm; it stops on failures. It never terminates agent, Colibri, LTO or N64 processes.
- Initial phase: **48 steps, 8x256 tokens, 98,304 learning tokens per arm**, INT4 QAT starting step 36; quantization/inference smoke testing, not capacity-quality optimization.
- Follow-up phase (conditional): **1,000 steps, batch32 x seq256, 8,192,000 tokens per arm**, QAT last 25%, 48-token maximum per persona eval prompt. Pilot candidates are A1 unshared KV, A2 shared KV, R5 five passes, R6 six passes, E1 Engram, and the best canary among M1/M2/M3 MoE based on expert drops, with router-balance tie-break. This is not sufficient to declare a winning architecture; 10k full study still needs a separate evidence review.
- All nine current canary architectures: A1 3-pass unshared KV; A2 3-pass shared KV; R5 5-pass shared; R6 6-pass shared; E1 Engram with shared KV; M1 Top-1 MoE per-step; M2 Top-2 MoE per-step; M3 Top-2 MoE per-layer routing; H1 Top-1 MoE + Engram, per-layer routing.

## Verified initial completed canary observations

Read-only from private `progress.json` and `training_launch_receipt.json` after successful exit, *before* this checkpoint was authored:

| Arm | 48-step cumulative train tokens/s | Exploratory FineWeb NLL | Routing diagnostic | Status |
| --- | ---: | ---: | --- | --- |
| A2 3-pass shared KV | 24,143 | 7.5354 | n/a | final+latest present, exit 0 |
| R5 5-pass shared KV | 17,005 | 7.5486 | n/a | final+latest present, exit 0 |
| M1 MoE Top-1 shared KV | 3,749 | 7.4011 | **26.53% expert-drop** at final step | final+latest present, exit 0 |
| E1 Engram-only shared KV | 13,391 | 7.4928 | gate mean ~0.745 final | final+latest present, exit 0 |

The A2 run used the historic 96-token persona-evaluation limit; newer canaries use only 16 generated tokens to quickly establish executable model/eval behavior. **Do not compare persona scores between these protocols**. Training throughput is measured host learning tokens/s inclusive of elapsed training-phase overhead, **not physical N64 generated tokens/s**. Extremely short canaries cannot be ranked by NLL.

H1 combined Engram+MoE Top-1 subsequently **completed 48/48 with exit 0**, 98,304 tokens, final cumulative training rate **5,141 tokens/s**, exploratory FineWeb NLL **7.4044**, **7.84% expert-drop**, router balance **1.0184**, and `engram_gate_mean` **0.6043**. The earlier near-zero Engram gate at intermediate step 40 was **transient**, not proof of permanent retrieval suppression; still verify trained Engram contributions and gradients independently. The sequential runner then launched M2 Top-2 per-step MoE.

## Data integrity caveat

The existing TinyStories validation includes 50 whole training duplicates (9,309 tokens) and instruction validation contains additional exact/partial overlap. The quarantined alternatives are not independent certified holdouts. Current trainer still logs those legacy validation values for historical comparability **only**. Do not claim clean generalization or promote a winner until new source-disjoint evaluation and factual/embodied heldout adjudication are available. Source-rights review remains incomplete; owner authorization is scoped strictly to private research.

## Next checks and decisions

1. Poll `series_20261011_v1.jsonl` and individual receipts. Confirm actual `final.pt` hashes and terminal exits. Identify any failed/blocked arm and stop rather than overwriting.
2. In M1/M2/M3 compare router entropy, capacity drops, load balance, and QAT stability; favor low-drop candidates over raw minimal loss.
3. Analyze H1's nearly-zero Engram gate and `Engram` ablation against E1; confirm gradients reach embedding tables before considering a longer hybrid pilot.
4. Compare A1/A2 and R5/R6 at the same pilot steps and frozen input hashes, and evaluate paired generated answers with identical caps. Use robust independent heldouts before winner declaration.
5. Independently measure N64 compute, PI traffic, tiered memory, ROM and SD retrieval. Both model-size fit and 1.0-1.5 tok/s acceptance need **physical console**, never extrapolation from Mac training throughput.
6. Preserve main-only, unrelated untracked files, all production operations and continued agent inference. Proceed through bounded increments on the next `Next` without re-asking context.
