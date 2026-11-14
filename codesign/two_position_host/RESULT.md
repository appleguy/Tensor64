# b-wza2: host two-position scaffold, incomplete

**Status:** The opt-in serial reference scaffold compiles, but it has not
completed target execution and is not a validated exact verifier. No layer-major
scheduler, weight reuse, measured lease trace, timing or speedup is established.
Only the source and evidence files in this directory are intended for version control.

`verify.c` includes the preserved G3 host replay and links its unchanged
`e2e_core.c`, integer kernels, trained router and T75 sampler. It is designed
to compare independent serial steps with speculative execution plus snapshot
rollback for both acceptance, first rejection and second rejection, then run
one subsequent step. It compares target token, logit and Q6 CRC, current route
IDs and gate bytes, expert-select calls, full decoder state (including KV),
sampler and token history. It requires the first two preserved T75 logit CRCs
and token IDs. This code is **compiled only**: none of those comparisons has
been observed passing. It is not a layer-major implementation. The snapshot
includes whole host state; it does not prove an N64 allocation fits. It lacks
EOS handling, resident-context boundary tests, explicit weight leases, route
collision coverage and a measured maximum-live allocation ledger. It is not
safe to promote as an exact speculative verifier without those and further
review. Host backend callbacks and replay globals require independent audit;
no physical ring/PI ownership is represented.

The scaffold also records and compares the ordered layer/expert selection
trace, with a fail-closed 256-event bound. A host-only fixture checked that
changes to an expert, layer, or trace length fail comparison. This fixture does
not execute a target trajectory; the trace comparison remains unverified on
the real bank and does not by itself demonstrate weight reuse.

Real-input replay attempt: `run.py verify --bank ... --timeout 5` printed
`prefill_position=0`, then timed out while reading the Engram bank; process was
sent SIGKILL and exited. An earlier manual attempt was also stopped after a
bounded wait. A 34-byte read at bank offset zero had succeeded, but subsequent
row reads stalled. The cause is unknown. No checkpoint was opened or hashed.
The preserved prior T75 log exists, but is prior evidence and not this run's
output. The bank is `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin`,
which resolves to the local Vault mount; the actual accessed rows were not
successfully obtained. No active or stalled verifier processes remained when
this note was written.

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
`codesign/binding_chain_750/lever10/shadow-off/host-t75.txt`; these anchors
have not been reproduced by this slice.

The host compiler is Apple clang 21.0.0 with `-O2 -fno-fast-math
-ffp-contract=off`; no GPU, emulator, SC64, server or device was used. On this
host ABI, `sizeof(e_state)=868320`, `sizeof(t64_t75)=2052`, and one snapshot
is 870896 bytes; the scaffold reserves four snapshots (3,483,584 B), excluding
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
executable. The bank was not hashed in this slice. `run.py` defaults to a
30-second execution deadline, max 120 seconds; a kernel-blocked process can
remain present briefly after SIGKILL, so check the handle after timeout.
