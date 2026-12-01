# Pause and handoff — tensor64-lead (SLM trial + fleet capacity), 2026-11-21T06:26Z

Written on the lead's stand-down order (Agent Mail 14115, 2026-11-21T00:13:43Z: "halt new
diagnostic work at a safe checkpoint, preserve artifacts, hand off and park your three assigned
Beads; do not stop/restart the permitted model services") and the earlier owner order of
2026-11-20T23:59:10Z. No new diagnostic work was started after reading it; the reference build
below had already completed, so it is reported as a finished artifact, not as work in flight.

Seat: `tensor64-lead`, GC session `gcwhs2-372`, workspace
`/Volumes/NVM/AI_Agent_Runtime/workspaces/lead/gas-city-wrx-herdr-single-20261120`.

## 1. Exact before-state at pause

Measured immediately before writing this file (read-only):

| Item | State |
|---|---|
| flux GPU0 (3090) | 0 MiB, 4 % util — idle, untouched |
| flux GPU1 (3070) | 7,224 MiB — `llama-server` Qwen3.8-Flash-Next IQ4_XS pid 14532 (flux-qwen), pid unchanged, not restarted |
| flux training | no torch/training process; run2 training complete, nothing resumed |
| SC64 | no capture or deployer process; `/tmp/tensor64-sc64-supervisor.lock` exists (0 bytes) and `flock` was **acquired and immediately released** → lock FREE |
| Mac Pro model jobs | none of mine running; no background poller or waiter started by this seat |
| Beads claims | `b-9jicq` (P1, in_progress) is the only claim held; `b-jzj1j` is the lead's, not mine |
| Repos | no commit, branch, worktree, stash or checkout change made by this seat this pass |

Nothing of mine is left running. Nothing was stopped to produce this state.

## 2. What landed this pass (durable, on NVM, outside any git repo)

All under `/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/lead/slm/`:

| File | Bytes | sha256 (16) | What it is |
|---|---:|---|---|
| `pebble_ref.py` | 14,713 | `ec6ae6a17a6c452d` | pure-PyTorch semantic reference: Mamba2 recurrence, attention with RoPE position offsets and masking, explicit conv/SSM/KV state |
| `parity_test.py` | 6,966 | `2c7dab8203581a7b` | 7-check parity harness on synthetic weights |
| `PARITY-RECEIPT.json` | 1,401 | `955648e626145180` | the receipt: 7/7 pass, 0.138 s, torch 2.15.0, 2 threads |
| `eos_contract.py` | 5,828 | `ded7ca8b5cf531fc` | per-arm declared-vs-tokenizer EOS resolver |
| `EOS-CONTRACT.json` | 8,592 | `5c51daf8bfbbe7ba` | 15 arms: 2 CONFLICT, 13 UNVERIFIED, 0 OK |

Reproduce exactly (CPU only, no GPU, no checkpoints, no `mamba_ssm`):

```
cd /Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/lead/slm
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-monad-ref-20261116/bin/python3 \
  parity_test.py --json PARITY-RECEIPT.json
```

Result: `7/7 passed in 0.14s` (mamba2 full vs incremental 3.0e-7 rel; attention full vs KV
cache 6.8e-8 rel; whole-model prefill+decode 7.8e-7 rel with identical argmax; right-padding
invariance 8.3e-8 rel; RoPE-restart negative control 1.9e-1 rel, i.e. it *must* differ).

Review and ACK documents from the same pass:
`../SLM-PEBBLE-TRIAL.md` (verdict, gate owners, ordering),
`/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-slm-codesign-20261120/LEAD-ACK.md`.

## 3. Measured / derived / projected — kept separate

- **Measured (host, this pass):** the 7 parity numbers above; the environment facts in §1;
  the earlier SimpleStories EOS conflict re-derived from cached files (config eos=2 vs
  `tokenizer.json` `1=[EOS]`, `2="!"`); the 109/109 artifact-manifest match at mtime
  `2026-11-20T22:13:19`.
- **Derived (arithmetic, not timed):** published Pebble decode recomputes the prefix every
  step, so for prompt 64 / new 64 it performs 6,176 token-forwards against 128 incremental —
  48.2× — and for prompt 512 / new 128, 73,792 vs 640 — 115.3×. Computed with a script, not
  estimated by eye, and it is a count, not a speed.
- **Projected (NOT measured):** every Pebble tokens/s row in the audit. Those assume an
  incremental runtime that does not exist in the published code. No speed number has been
  produced by this seat.

## 4. Blockers (both need the owner, neither is mine to take)

1. **Build route for `mamba_ssm` + `causal_conv1d`.** Neither is installed in any of the 44
   Mac Pro venvs, and neither is in flux `/home/tech/t64/.venv` (torch 2.14.1+cu130, CUDA
   available, **no `pip` binary, no `nvcc`**). Options: compile on flux against torch
   2.14.1+cu130; install a prebuilt wheel matching that CUDA; or build for Mac MPS. Until one
   is chosen, the published wrapper cannot even be imported, so real-checkpoint parity and the
   quality panel are both impossible — the CPU reference above deliberately needs none of it.
2. **Authorized evaluator for the blind panel (T64-SLM-Q).** Not this seat and not the
   research lane. T-34 private frozen G1(b) panels only with that evaluator; G2-B panels stay
   UNCLEAN until then.

Two secondary, already recorded: the canonical-checkout transport question lives in `b-jzj1j`
(git over CIFS measured at 55 s for a status, symlinks and flock unsupported) and the tokenizer
of record (SPEC 16K vs run2 8K) is still unresolved.

## 5. Safe-to-resume points (exact)

- **Reference/protocol work (no resources):** resume freely from `slm/pebble_ref.py`; everything
  it needs is on NVM and CPU-only. Nothing to reconstruct.
- **Checkpoint parity (T64-SLM-N GPU leg):** blocked on blocker 1. On resume, the first step is
  to load the real checkpoint's `in_proj`/`conv1d`/`A_log`/`D`/`out_proj` into `Mamba2Ref` and
  compare against `mamba_ssm`'s own fast path on the same weights — that comparison, not this
  harness, is the checkpoint-parity evidence.
- **Quality panel (T64-SLM-Q):** blocked on blocker 2; needs an admitted GPU (flux 3090 is idle
  and unleased, but admission is dispatch's, not mine) and the EOS override named per arm.
- **SC64 / physical (T64-SLM-K, H):** lock is free and no session is active; nothing was
  prepared, so this starts from the queue's own gates.
- **Fleet/console work:** `b-xk7f6` (WRX lane capacity) and the Herdr naming/session records stay
  where they are; `HERDR-NAMES.md` and `HERDR-SESSION-RENAME.md` need no rework, and the
  session rename is still unexecuted by design.

## 6. Parked, not dropped

`b-9jicq` keeps its claim and its comment trail (ACK + EOS contract + environment truth); the
resume point is §5. Nothing is closed, nothing is reassigned, no state was destroyed.

Next-difficulty: 2.5 (resume needs one owner decision, then a mechanical load-and-compare; the
design ambiguity is already settled)
