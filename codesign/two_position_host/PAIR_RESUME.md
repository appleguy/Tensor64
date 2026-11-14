# Resumable two-position CPU experiment

`python3 codesign/two_position_host/run.py pair-resume --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin --timeout 120`

This opt-in private harness executes unchanged archived CPU kernels with two
retained worker stacks. The backend and replay globals have **one active owner**:
the workers never execute target kernels concurrently. There is no general
reentrant decoder API, no physical-console evidence, and no timing or speedup
claim. The source and asset provenance and the guard's immutable-asset and
exclusive-process assumptions are those in [RESUME.md](RESUME.md) and
[FRONTIER.md](FRONTIER.md). The runner checks source pins but does not re-hash
the bank for this invocation.

For the actual 127-position prefill, the first worker pauses at next-route
publication, after its layer-0 KV store. The candidate begins from a private
copy of that partial state and the published routes/gates, using a controlled
non-EOS draft. It pauses at its own route publication, resumes its original
stack through its layer-0 routed expert, and waits in `prepare_layer` **before**
the next layer can touch its Engram state or attention. A per-layer readiness
array admits only layer 0 while the first worker is paused. The test confirms
the candidate has made one layer-0 visit and zero layer-1 visits at this
fence. It snapshots the candidate's private state and replay/model context,
restores and verifies the first owner's guarded state, and runs the first
worker to completion.

This initial schedule is deliberately coarse: the first worker completes the
entire first position before any other layer is made ready. On acceptance,
the harness verifies the sleeping candidate has not changed, imports the
first position's completed KV banks for layers 1 through 9, retains the
candidate's layer-0 bank containing both positions, and restores its saved
backend/model and Engram context. It copies the sampler that has observed the
first actual winner exactly once. The candidate then resumes its retained
stack; `prepare_layer` checks the readiness bit on every layer visit. All 20
visits are gated. This is a real two-position computation but it does not yet
advance the two positions layer by layer or demonstrate expert-weight reuse.

For the matching draft 468, the full second decoder snapshot (including every
KV byte, logits and Q6), sampler, history and stop state, ordered selections,
routes/gates, result, and final model struct matched uninterrupted serial
execution. The serial anchors are first winner 468 / logits CRC `9e56d48b`,
second winner 1416 / logits CRC `671f6a47` and second Q6 CRC `4e1bd27b`.
This is evidence for this one real-bank trajectory and host configuration,
not a general proof of equivalence across tokens or models.

For wrong draft 469, the target first winner is 468. The worker waiting at the
layer-1 fence is aborted, without observing the draft or running a second
full target. The committed first result and full snapshot match serial; the
candidate's pre-expert prefix matches an independently calculated wrong-draft
serial prefix. The actual discarded work includes the candidate's complete
layer-0 attention/shared and routed-expert computation and one expert select;
the reference prefix is validation work, not work charged to the candidate.

The test rejects EOS drafts, out-of-range drafts, stopped input and a state
with fewer than two slots before candidate admission. This harness declines
the one-slot case; the separate serial pair controller handles it. It also
uses a **controlled test override** treating winner 468 as EOS, then verifies
the waiting candidate is aborted before resumption and the draft is never
observed. This is not a real EOS trajectory: the actual tokenizer-bound EOS is
1 and is restored after the test. An injected mutation of the sleeping
candidate is detected before KV import; the candidate is aborted and the
adapter poisoned. A foreign thread cannot start or finish the first owner.
The separately retained first owner guard, `frontier` interference regression,
and component EOS tests cover additional cases, not arbitrary outside writes or
uncooperative threads.

The [recorded CPU log](pair-resume-real-20261113.log) contains the bounded run.
Further progress requires an explicitly owned backend and a per-layer first-KV
producer fence that can suspend/resume the first worker before completing the
whole token, plus careful accounting for the expert work and context/asset
lifetimes. The current host replay depends on mutable globals and saved C
stacks; this implementation cannot safely serve concurrent callers or claim an
N64 layer-major schedule.
