# b-wza2: host two-position scaffold, incomplete

**Status:** The opt-in serial reference scaffold completed one real-input host
replay and three serial accept/reject checks; it is not a validated general
exact verifier. No layer-major
scheduler, weight reuse, measured lease trace, timing or speedup is established.
Only the source and evidence files in this directory are intended for version control.

`verify.c` includes the preserved G3 host replay and links its unchanged
`e2e_core.c`, integer kernels, trained router and T75 sampler. It is designed
to compare independent serial steps with speculative execution plus snapshot
rollback for both acceptance, first rejection and second rejection, then run
one subsequent step. It compares target token, logit and Q6 CRC, current route
IDs and gate bytes, expert-select calls, full decoder state (including KV),
sampler and token history. It requires the first two preserved T75 logit CRCs
and token IDs. Those checks passed on the single run described below.
It is not a layer-major implementation. The snapshot
includes whole host state; it does not prove an N64 allocation fits. It lacks
general resident-context and EOS coverage, validated weight leases, route
collision coverage and a measured maximum-live allocation ledger. It is not
safe to promote as an exact speculative verifier without those and further
review. Host backend callbacks and replay globals require independent audit;
no physical ring/PI ownership is represented.

The scaffold also records and compares the ordered layer/expert selection
trace, with a fail-closed 256-event bound. A host-only fixture checked that
changes to an expert, layer, or trace length fail comparison. The real-bank
run compared 20 selected experts per decoded step and does not demonstrate
weight reuse.

**EOS-aware follow-up, 2026-11-13:** `run.py` SHA-checks the existing
`experiments/g2b_tokenizer/p1_v1/{tokenizer.json,id_map.json}` and requires the
EOS ID and special-token text to agree with the tokenizer vocabulary and added
special-token record. Their SHA-256 values are respectively
`21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c` and
`3757296ddc6931f471e28e7f010bb8b7177a0c19747f4e134678fedc0444f4d0`.
They give EOS ID 1. The map itself says **PROVISIONAL; bind with prereg R8**;
this checks the repository visitor-tokenizer contract, not an independently
attested historical checkpoint-to-tokenizer binding. Direct C callers are
responsible for supplying the verified control ID; use the Python runner.

The shared `pair.h` controller emits an actual EOS once, never evaluates a
continuation after it, and rejects a proposed first EOS without observing it
when the actual first winner is different. Stop state is part of snapshots and
prevents later steps and observations. Controlled CPU fixtures exercise EOS at
both positions, accepted and rejected proposals, false EOS proposals, rollback,
and repeated calls after stopping. These fixtures control winners; they are not
measurements of the target model. `test_binding.py` checks both digest failures.
The real-bank path uses the same controller and unchanged integer target kernels.
The runner builds into a temporary directory so existing shared binaries survive.

With `verify --boundary --timeout 120`, the real-bank trajectory emitted EOS
at decoder position 147. Replaying that actual snapshot with accepted and
rejected first EOS proposals matched the serial target result and full snapshot,
and repeated pair calls and observation were refused after stop. The earlier
three accept/reject cases and added false-EOS draft cases also passed. The
boundary itself was **not reached** under this EOS-aware contract: the command
intentionally exits 11, rather than reporting a boundary pass. The historical
boundary runs below were EOS-unaware diagnostics. This EOS run does not exercise
a real second-position EOS or prove general exactness. The ordinary `verify`
run exited 0 ([log](eos-real-20261113.log), SHA-256
`9636282dd026f8432c7f7696f7e34c2d80b7da1032a54b02c796fa3d7d81b5ec`);
the EOS-aware boundary attempt exited 11 ([log](eos-boundary-20261113.log),
SHA-256 `1f694ce692935f8060332be2c263259b7d7d72276defb27b3ee8f64d699276a6`).

**Controlled EOS-aware boundary, 2026-11-13:** the pair controller now queries
remaining context before touching the committed state. At one remaining slot it
runs and emits only the first target winner, records `capacity_limited`, and
never evaluates a second position. At zero slots it rejects admission without
mutating the committed snapshot or invoking step/observe. A state already
stopped by EOS returns the existing sticky no-op instead.

`run.py verify --bank <bank> --controlled-boundary --timeout 120` exited 0.
Starting with the preserved 128-token prompt and real-bank decoder snapshot, it
appended 128 copies of prompt token 6 by teacher forcing, running the unchanged
CPU target at each position and updating history/sampler with the forced input.
Intermediate predicted winners were discarded, not emitted. Thus this is a
controlled artificial prompt, **not the natural generated trajectory**. At
position 255, the actual target winner was 13620 (non-EOS). Both matching and
wrong first drafts produced the same result and full decoder/KV/sampler/history
snapshot as serial execution, with no second step; the next pair was rejected
without snapshot mutation. The usual preserved anchor and real-bank cases also
passed. See [controlled log](controlled-boundary-20261113.log), SHA-256
`d8b1a19076e93af2363d5be18849ba51ce139e08d7a1fe68f8fc48e404d2dfa0`.

`run.py eos-check --timeout 10` additionally tested synthetic one-slot cases
with EOS and non-EOS winners, accepted and rejected first drafts, a false EOS
draft, and no callback after stop or zero-capacity rejection. These controlled
winners do not establish a real-bank EOS winner at the last slot. The natural
generated trajectory still stops at EOS at position 147; it did not reach the
boundary. A `--boundary` regression recheck exited 11 and reproduced the prior
EOS boundary log byte-for-byte. This host scaffold is not a layer-major implementation or evidence
of physical behavior or speedup.

**Resumable host pair:** an opt-in CPU experiment now retains the second stack, gates its per-layer visits on first-position KV, and matches full serial state for a controlled accepted draft. A wrong draft is discarded at the first missing-KV fence, with its layer-0 expert work counted; controlled EOS and interference aborts pass. The first position is advanced to completion before later candidate layers, so this is not demonstrated layer-major reuse. See [PAIR_RESUME.md](PAIR_RESUME.md).

**Layer-0 speculative frontier:** an opt-in CPU probe executes a real second-position layer-0 prefix while the first position is paused after route publication. Matching and wrong controlled drafts matched serial-prefix reference fields; first-position full serial equivalence and abort checks passed. Later-layer KV is observably unavailable, and the candidate is discarded rather than resumed. See [FRONTIER.md](FRONTIER.md).

**Single-position host suspension:** an opt-in callback-based adapter now pauses the preserved CPU call stack after next-route publication and resumes it under exclusive ownership. Two real-bank single-position comparisons matched full decoder/KV, routes and gates, logits/Q6, sampler and history, and guarded interference was rejected. This is not a concurrent or layer-major implementation; the ownership and asset immutability limits are in [RESUME.md](RESUME.md).

**Route causality:** an observational real-bank host callback showed that the
next-position routes are published only after the first selection callback and
matched the second-position routes in accepted and wrong-draft cases. A
source-pinned symbolic checker fails closed on unavailable routes and refuses
unsupported second-layer execution/full certification. See
[CAUSALITY.md](CAUSALITY.md) for the blocker and concrete next adapter step.

**Host selection and modeled leases:** the opt-in `--lease-trace` run captures
ordered real-bank expert selections for acceptance and rejection. A separate
CPU model derives per-group expert unions, explicit hypothetical lease events,
and a conservative ledger for declared components. It is not a demonstrated
layer-major schedule, total-memory bound, Tick price, or physical measurement.
The modeled work includes the evaluated wrong-first candidate. See
[LEASES.md](LEASES.md) for byte counts, raw traces, assumptions and omissions.

**Real-input host run 2026-11-13:** `python3 codesign/two_position_host/run.py
verify --bank /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin
--timeout 60` returned 0 after 127 prefill positions. It reproduced token
468 / logit CRC `9e56d48b`, then token 1416 / logit CRC `671f6a47`. The
accept-both, reject-first and reject-second cases passed serial snapshot,
route-trace and next-step checks; the first/second routes differed in three
layers. A preceding attempt returned 7 because the bounded route counter
accumulated across prefill tokens; resetting it per step fixed the scaffold.
The bank SHA-256 was independently read as
`ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc`, matching
its manifest, whose original checkpoint-to-row provenance is explicitly
unattested. A subsequent independent reproduction with the current exporter
and packer matched all eight checkpoint-derived row files and the full bank
byte-for-byte; see [lineage/RESULT.md](lineage/RESULT.md). That reproduction
does not establish the historical invocation or numerical runtime equivalence.
This does not establish layer-major reuse, N64 memory fit, EOS/context
coverage, physical timing or historical checkpoint derivation.

**Resident-context check, 2026-11-13:** the same pinned 128-token prompt and
real bank were replayed with `run.py verify --bank <bank> --boundary --timeout
120`. Starting at the prefilled state, the scaffold serially consumed its T75
outputs until position 255, copied that actual history, and checked that two
independent steps at position 255 returned identical results and complete
snapshots. At position 256, a further step was refused without changing the
saved decoder, sampler or token-history snapshot. The run also reproduced the
two pinned output anchors and all three existing accept/reject cases. It treats
tokens as ordinary IDs even if one is EOS; it does not test generation stop
semantics, a two-position speculative batch across the boundary, N64 memory
fit, or physical behavior. The bank input is still subject to the pinned SHA
and lineage limits above.
The [run log](context-boundary-20261113.log) has SHA-256
`0a19ab896c7e2533c7217f7a18fe3dc15f1e737a7e6b353b3b24ace09fee9c1a`.

**Two-step boundary follow-up:** the same real-bank trajectory was advanced to
position 254. The serial scaffold executed positions 254 and 255 on independent
snapshots, checked result and full snapshot equality after observing both
winners, and refused position 256 without mutation. It also speculated a
wrong first draft at 255, restored the snapshot after position 254, and replayed
the true winner to the same final state. This is a boundary-specific serial
scaffold check, not an integrated layer-major batch or an EOS test. It does not
establish memory fit or physical behavior. The
[run log](context-pair-20261113.log) has SHA-256
`b9d610d60b57f201085d050e70a860b4dbda4854810c87eca708150c695052d2`.

Earlier real-input replay attempt: `run.py verify --bank ... --timeout 5` printed
`prefill_position=0`, then timed out while reading the Engram bank; process was
sent SIGKILL and exited. An earlier manual attempt was also stopped after a
bounded wait. A 34-byte read at bank offset zero had succeeded, but subsequent
row reads stalled. The cause is unknown. No checkpoint was opened or hashed.
The preserved prior T75 log is the source of the anchors reproduced above. The bank is `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin`,
which resolves to the local Vault mount. No active or stalled verifier processes
remained after the completed run.

**Actual host component check:** `python3 codesign/two_position_host/run.py component --timeout 10`
passed using the archived trained router and rank head with the real prompt's
last token (6) as the head input. It exercised the actual target integer
quantization/GEMV and T75 sampler, the initial trained router twice, and a
snapshot rollback with a repeated seen token. It printed:

```
off_trajectory=1 input_token=6 initial_routes_crc=11107d2c initial_gates_crc=d884dadb head_q6_crc=5c97b242 winner=8903 repeated_seen_rollback=pass
```

This is an **off-trajectory component fixture**: directly feeding an embedding
to the rank head is not a decoder hidden state. It is not evidence of actual
T75 token 8903, two-position correctness, route collisions or performance. The
first two actual serial-output anchors expected by the compiled scaffold are
468 / `9e56d48b` and 1416 / `671f6a47`, sourced from the prior preserved
`codesign/binding_chain_750/lever10/shadow-off/host-t75.txt`; the host run above reproduced these anchors.

The host compiler is Apple clang 21.0.0 with `-O2 -fno-fast-math
-ffp-contract=off`; no GPU, emulator, SC64, server or device was used. On this
host ABI, `sizeof(e_state)=868320`, `sizeof(t64_t75)=2052`, and one snapshot
is 870896 bytes; the EOS-aware scaffold reserves six snapshots (5,225,376 B), excluding
model, weights, backend and temporary allocations. These are host sizeof values,
not a peak-live measurement or N64 memory estimate.

Archived input root: `codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2/`.
SHA-256 pins for inputs actually used by the component check:

- `source/benchmarks/n64/e2e_decoder_v1/e2e_core.c`: `356680d05ca11b71482f0486b5a5d9fedfb84f8b1da5c02e9e911ee975111377`
- `host_engram_replay.c`: `0e0f5138b16fcf892a3727f9164309457f5189eb708eca8dc2389d6bbabf2f7c`
- `host_binding.h`: `e6ddb733b8f1776f2405c78429aaff97f8d1bab2fa9caa40ffeaab6967162382`
- `g3_trained_router.h`: `91ab939fd84b8575c3d6720f92c75ca8ae00a6ba98e1674a022f6b3a875cd7d8`
- `t75_sampler.c`: `82141bdeefa9f88c9f1786b9804eddca0fd2a3ee83a4685608e5e1a3432fd35f`
- `build/obj/fsroot/g3_router.bin`: `2b950e101cc55700147a60fbddc5f973691ddb4293b14bcec991057a96c833a0`
- `build/obj/fsroot/g3_rows.bin`: `a7104e82dedac9527b5ef71e8dc9728f4898c50db6084bc3521aa61795cd0792`
- `build/obj/z3_head_host.bin`: `81d88e04448a94f1260413c502d234447fac40f5501bf3138d116872ede0ee01`

The first five filenames after the first share its source directory. The prompt
binary SHA-256 is `80dd5182131c7be3b12a9f89b1ce5d5209e6c1fc0ab203c5c91409810b5094fe`;
token 6 was checked against that preserved prompt, not read by the component
executable. The bank hash is recorded above. `run.py` defaults to a
30-second execution deadline, max 120 seconds; a kernel-blocked process can
remain present briefly after SIGKILL, so check the handle after timeout.
