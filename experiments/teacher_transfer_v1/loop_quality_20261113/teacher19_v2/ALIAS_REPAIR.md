# Teacher19 multiprocessing alias repair

Actual recorded starts contain `__mp_main__` and `__main__` with the same
pinned staged trainer hash. Python multiprocessing uses the additional name;
the original verifier treated it as an independent unpinned module and stopped
both recipes after training. Checkpoints and original execution records were
retained; neither original recipe reached export or evaluation.

The repaired verifier accepts this one alias only when both names are present
and both hashes equal the manifest-pinned staged trainer. The actual trainer
argv still must resolve to that staged file. Unknown aliases, a missing main,
unequal hashes and equal-but-unpinned hashes reject. Every existing source,
input, config, run, counters, journal chain and final-checkpoint check remains.
This is on-disk source identity, not authentication of loaded bytecode.

Repaired verifier SHA256: `9b332cfc5a0dea7113a6c1e1d24a6e831e85ddd3e50f27b9e5b7eb700bb87588`.
The integration suite passes 42 CPU cases, including the actual recorder,
versioned staging and post-training receipt gate, successful alias, six bad
alias/argv cases, and the existing corrupt/incomplete/input/source/claim gates.
Heavy training/export/panel commands in these tests are stubbed; no GPU result
is inferred from these tests.

## Existing pair continuation

Do not modify the running/original staged source, recipe, manifest or execution
records; do not rerender the original bundle or restart optimization. The
checked-in rendered recipe/manifest still describe the original deployed
bundle. A future fresh bundle must be rendered with its own identities.

For the existing pair, stage this exact repaired verifier at a new exclusive
T-only path outside the old source root, separately pin its bytes, and retain
the old immutable manifest and source root. Check the original recipe and
manifest pins, every original manifest entry and source tree/import resolution
before calling the repaired verifier with the original run ID, full original
expected config and all four expected inputs. Preserve original receipt bytes
and their hashes. Capture each successful final.pt hash as a new continuation
receipt; any other verifier rejection blocks export and panels.

Only after those checks and fresh GPU lease/vacancy/T40GB guards may the
already authorized pair resume at export/panels. Never rerun the old recipe
through its optimizer or clear old item claims. Retain checkpoints, use unique
continuation attempt identities/status and finite per-arm END/ERROR delivery
from a durable path outside launcher worktrees. Original ERROR statuses stay
historical; a new successful continuation must not overwrite them. No teacher
winner, answer-correctness claim or default change follows from one seed pair.
