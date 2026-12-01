# Ready helper brief — verify the Pebble-10M GEMV shape list

Status: **prepared, not submitted**. On 2026-11-21 all local helper templates were at capacity
(WRX: 4× `wrx-deepseek` + 1× `wrx-sabi` active; Studio: 2/2 active incl. this seat; `mac-qwen`
in a known admission error; flux GPU1 `llama-server` holding 7,216 MiB of 8,192). Submit this
verbatim when a slot frees; do not queue it behind an occupied slot.

Owner of the task: `tensor64-lead`. Backend: whichever of `wrx-deepseek` / `wrx-sabi` is free,
CPU-only. Repository: `/Volumes/NVM/AI_Coding_Projects/Tensor64` (read-only for this task).

## Why

The Co-design C lane's whole timing model rests on one shape list: "one-position Pebble-10M
incremental decode, 21 shape-exact GEMVs, 6 Mamba state updates, 2 attention blocks". Every
number downstream (489/653 ms, 7.0875 MB PI/token) is a function of those shapes. Nobody has
re-derived the list from the model source since it was written into the simulator.

## Bounded task

1. Read the canonical Pebble-10M definition in the repo (config/dataclass/config JSON and the
   Mamba2 + attention module definitions). Do not run training, do not load checkpoints, do not
   touch GPUs.
2. Extract, for one-token incremental decode: `d_model`, `n_layer`, `d_state`, `d_inner`,
   `nheads`, `head_dim`, `conv_kernel`, `vocab_size`, `tie_embeddings` (or "absent"), and the
   per-layer projection list with exact `(out_features, in_features)`.
3. Print two tables: (a) the derived GEMV shape list numbered 1..N with a `same_as` column, and
   (b) the count of state-update tensors (A/B/C/dt/D and conv state) and attention blocks.
4. Compare against the simulator's own list in
   `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-slm-codesign-20261120/kernel-sim-v2/pipeline.py`
   (`GemvConfig`/builder section). Report every shape that differs, plus the delta in
   multiply-accumulate count. State plainly if the simulator list matches.
5. Output one markdown file at
   `/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/lead/helper-out/shape-audit-<date>.md`
   with the config values, both tables, and a final line: `VERDICT: MATCH` or
   `VERDICT: MISMATCH <n> shapes` plus the summed MAC delta.

## Limits

- Read-only on the repo; write only inside the output path above.
- No GPU, no SC64, no console, no `pip install`, no network beyond reading local files.
- If the model definition is absent from the repo, stop and say exactly which file you expected
  and what you found instead — that is a complete answer, do not substitute a guess.
- Ten files read is plenty; do not read the whole repo.

## Acceptance (lead)

Re-derive two of the reported shapes independently from the config before accepting; the verdict
line must be backed by a shape table, never by prose.
