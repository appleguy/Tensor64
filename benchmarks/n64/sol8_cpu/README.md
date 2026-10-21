# SOL8 CPU-side decoder optimization (isolated lane H)

The SOL8 workstream optimizes the SOL5 full-context decoder *without changing*
its five-prompt token IDs or FP32 logit CRCs. Only this directory and new
`docs/research_notes/manual_sol_20261020/sol8_*` files belong to this workstream.

## Canonical authorities

- Plan: `docs/research_notes/manual_sol_20261020/sol8_plan.md`.
- Results: `docs/research_notes/manual_sol_20261020/sol8_results.md`.
- Numerical reference (private; do not commit or dump it):
  `/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol5/expected.json`.
- Console measurements and build artifacts go exclusively to
  `/Volumes/NVM/Tensor64-Private/working/sol8_cpu/`.
- Untracked builder/compile scratch goes to `/Volumes/NVM/AI Agent Runtime/tmp/sol8/`.

## HOST-only oracle gate

```sh
python3 -m unittest discover -s benchmarks/n64/sol8_cpu -p 'test_*.py' -v
python3 benchmarks/n64/sol8_cpu/check_oracle.py \
  --reference /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol5/expected.json \
  --candidate PATH_TO_NEW_BUILD_DIRECTORY
```

The comparison requires matching 128 prompt IDs, generated tokens and logit
CRC32 for every one of five prompts; matching numerical contract metadata;
and the candidate build's manifest/oracle SHA binding if present.
**A passing HOST gate is not an N64 run.** A fresh candidate must regenerate
its independent oracle from modified CPU source, not reuse `--oracle-cache`
to hide numerical changes.

## Hardware policy

Only the authorized `scripts/run_sol5_pipeline_v1_physical.py` runner inside
`sc64_session`; obtain `sc64_reserve` slot `--who sol8` before a batch, release
afterward. Preserve >=60 seconds globally between sessions, stop without retry
on guest crash or AUX failure, and leave the SC64 parked on exit. No physical
access occurred in the initial SOL8 planning / HOST-baseline-oracle unit.
