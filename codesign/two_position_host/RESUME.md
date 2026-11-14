# Single-position host suspension experiment

`python3 codesign/two_position_host/run.py resume --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin --timeout 120`

This opt-in executable owns a private copy of the host snapshot, the model,
the backend table, and the archived replay's process-global state. A worker
runs the original `step`/`e_step` to the first next-route publication and
waits inside the callback, retaining its entire C stack. The owner then resumes
that same worker and observes the selected token. This is an in-process stack
suspension, not a serializable continuation, a second-position execution, a
layer-major schedule, or demonstrated reuse. Only the original owner thread can
start or finish, and a second admission while paused is refused. The adapter
accepts only the known CPU backend with its original optional callbacks and
stage hook absent. On detected interference it wakes the worker to exit from
the callback without completing `e_step`, joins it, leaves the caller's output
unchanged and permanently poisons the adapter. Abort relies on this specific
CPU replay having no backend cleanup callback; it is not a generic core API.

At the pause, the guard snapshots the full private decoder/sampler/history,
model, backend table, row and ID buffers, norms, route/select trace and replay
counters, bank handle/offset, model asset pointers and sizes, and stage hook.
The test separately toggles decoder state, IDs, model and backend, and confirms
that each is detected; it then leaves a decoder mutation in place and checks
abort and poisoned admission. A foreign thread's start and finish and a
competing start by the owner are rejected. The guard does not hash the contents
of loaded weight/expert/fused assets, detect arbitrary external file changes,
protect the suspended stack, or make unsynchronized third-party access safe.
Those inputs are assumed immutable and all other access to replay globals is
forbidden for the adapter's lifetime. In particular, this private executable is
not a safe shared-library or concurrent-service interface. A compliant owner
must inspect no mutable state except through a future guarded API; the test's
in-process probes intentionally violate the contract while the worker is asleep.
The enclosing runner provides the deadline, not the adapter itself.

The runner verifies the existing `causality.py` source hashes and makes a
private temporary copy of `verify.c` with only its `main` symbol renamed;
archived target sources and kernels are unchanged. The runtime assets follow
`run.py`'s preserved paths; the separate prior bank provenance is in
[RESULT.md](RESULT.md). This invocation does not re-hash the bank or attest its
historical checkpoint. EOS is loaded through the tokenizer-bound mapping (the
mapping remains provisional). Existing `step` and `emit` enforce the snapshot's
stopped state and EOS observation; no speculative or rollback semantics are
introduced here.

For each of the first two generated positions after the 127-position prefill,
the test compares uninterrupted serial execution with pause/resume from the
same snapshot. It compares the entire `e_state` bytewise (including KV, logits,
Q6 and current/next routing and gates), the complete sampler and token history,
stop flag, model struct, winner, logits/Q6 CRCs, ordered expert selection
trace, published routes and publication position. The known token/logit
anchors are also required. Model pointer equality is checked, but pointed-to
asset contents are governed by the immutability assumption above. This is two
independent single-position comparisons along one real-bank host trajectory,
not a two-position experiment or general proof of equivalence.

The [recorded CPU run](resume-real-20261113.log) reports positions 127 and 128,
20 selects each, token 468 / CRC `9e56d48b` / Q6 CRC `c4913c6f`, and token
1416 / CRC `671f6a47` / Q6 CRC `4e1bd27b`. No timing, emulator, or physical
console conclusion follows. The next practical step is an explicit, independently
owned backend and a core continuation representation that exposes causal KV and
layer boundaries; the current call stack and process globals prevent safely
running another position while this one is suspended.
