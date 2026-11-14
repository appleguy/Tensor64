# Real-kernel layer-0 speculative frontier

A later experiment retains the candidate stack and completes an accepted second
position after a first-KV fence; see [PAIR_RESUME.md](PAIR_RESUME.md).

The opt-in `run.py frontier --bank <real-bank> --timeout 120` experiment
executes a **second-position layer-0 prefix** while the first position's CPU
worker is suspended immediately after publishing its next-position routes.
This is a host experiment, not a complete second-position decoder,
layer-major schedule, physical measurement, or performance result.

At first position 127, the pinned archived `e2e_core.c` has stored that
position's layer-0 KV before attention and publishes the next routes after the
shared FFN, before the first routed expert. The probe copies that partial state
and its token history, sets the private candidate's position to 128, loads its
real Engram rows for the proposed token, and runs the unchanged CPU `e_step`.
Its own callback stops the candidate at its layer-0 route publication before
its expert, using `pthread_exit` to discard that candidate's stack. The
candidate's stored state is evidence only; it cannot be resumed or committed.
The probe never executes a later candidate layer. It rejects EOS and a full
context before starting a prefix. It does not infer a winner or emit a token
from that prefix.

The first worker remains asleep. The owner temporarily transfers exclusive use
of the legacy model, backend, row buffers, counters and bank handle to the
candidate, joins that worker, then restores and checks the first worker's
guarded snapshot before resuming it. The first `e_state` must stay unchanged;
a failed check or prefix failure poisons and aborts the first continuation.
The `resume_check` CPU-backend and immutable-asset restrictions still apply.
Only the private harness controls the globals, and candidate and first kernels
never execute concurrently. This is a sequential ownership handoff using
legacy process globals, not independently reentrant backend instances; it is
unsafe if unrelated threads or external actors access those resources. The
existing guard's limitations, including immutable asset contents and arbitrary
unsynchronized interference, remain as documented in [RESUME.md](RESUME.md).
A failed candidate thread join terminates the private process rather than
restoring globals while the candidate might still be running.

The controlled drafts are 468 and 469. They are test fixtures provided before
the suspended first computation finishes, not predictions produced by an
implemented draft model. After both prefixes, the probe resumes the first
position and compares its full state, sampler, history, result, model and
replay buffers to an uninterrupted real-bank serial first step. Its winner is
468. For each draft, a second reference prefix starts from that completed
serial first state and follows the same real CPU path. The comparison checks
layer-0 KV banks and scales, the layer-0 attention and FFN scratch arrays,
quantization, current and published routes/gates, and residual/shared state.
It is intentionally not a comparison of the full candidate `e_state`: later
layers still lack the first position's KV. The test verifies that layer-1 KV
actually differs from the completed-first reference and refuses to run it.
The wrong draft's one candidate select and resident shared/attention prefix
are real discarded work; no second routed expert or full second target runs.
EOS/full-context admission and guard restoration are checked. An injected
mutation of the first owned state during candidate execution makes restoration
fail, leaves the output untouched, and aborts and poisons the first worker.

On the preserved input the [recorded log](frontier-real-20261113.log) reports
both matching prefixes, one selection each, the layer-1 KV mismatch, and the
full first-step equivalence. Two cases from one trajectory do not establish
general exactness. The router's published second-position route is available
at this point; no expert-weight transfer or physical reuse has been measured.

The next continuation must retain the second stack or represent its live
`g/r/l`, `step_base`, layer-specific `W`/step embedding, `x`, normalized FFN
input, shared output and quantization state. It must restore the correct
per-position backend/model expert pointers and Engram pass/row context, and
supply each earlier-position layer KV before permitting that candidate layer.
EOS or rejection must discard this partial work without sampler observation or
committing candidate state. Only after a complete second target can match an
uninterrupted real-bank serial execution should a lease schedule or weight
reuse claim be made.

Source provenance is inherited from the SHA-pinned `causality.py` check and
unchanged archive described in [CAUSALITY.md](CAUSALITY.md). `run.py` creates a
temporary copy of `verify.c` with its entry point renamed and compiles the
archived `e2e_core.c` directly. The bank is not re-hashed by this run; its
prior lineage and limits are recorded in [RESULT.md](RESULT.md). The
EOS mapping is tokenizer-bound but provisional.
