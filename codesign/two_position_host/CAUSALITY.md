# b-wza2: route publication and fail-closed host gates

**Status: partial necessary-condition checker, not an executable layer-major
verifier.** The checker rejects a second-position expert acquisition until the
first position's next-route publication is supplied; it deliberately refuses
second-position layer execution and full-schedule certification because this
scaffold cannot demonstrate the required per-layer prefix and causal KV state.
No GPU, console, emulator, physical timing or Tick price is involved.

A later host experiment executes a bounded second-position layer-0 prefix
with real kernels and demonstrates the next KV blocker; see
[FRONTIER.md](FRONTIER.md). The symbolic checker remains fail-closed for a
complete second-position schedule.

## Actual host evidence and counterexample

The source-pinned preserved G3 host core starts each `e_step` by copying
`moe_next` and `g3_gate_next` to the current routes/gates. In the group/loop
nest it calls `prepare_layer` and `moe_select` before that layer's attention
and shared FFN. After the first layer's shared down projection, it forms
`src[d] = x[d] + g3_shared[d]`, computes the **next** position's trained
routes/gates, and only then invokes `moe_routes_ready`; this happens before
that layer's routed expert math. See archived `e2e_core.c:253-285,310-355`,
and `stage_trained_router.py:20-88`. This is the actual captured core, not an
assumption that the next route exists at the beginning of the token.

The host replay's `select_expert` selects pointers in `m->moe_w[layer]` from
`s->moe_current`; `replay_prepare_layer` uses `g_tok_pass`, `g_state`, and
Engram row globals (`host_engram_replay.c:58-80,102-120`). The unchanged core
executes the entire token inside one `e_step` call. It has no public stop after
shared FFN or resume-at-layer interface. These mutable globals and pointers,
shared/quant scratch, route/gate state, KV/frontier and input history all need
an ownership/continuation design before interleaving positions is justified.

An observational callback added to the scaffold records actual publication;
it does not alter kernels or router state. With the preserved real bank and
prompt, the first expert-selection callback was layer 0; the next routes for
position 128 were published after exactly one selection callback, and they
matched every second-position current route for accepted and wrong-first-draft
cases. At physical layer 4, the first route was expert 9 and the next route was
expert 6. The accepted first draft was 468, the wrong draft was 469, and the
first target winner was 468. For the wrong draft, the serial host performed all
20 second-position expert-select callbacks before rolling back its speculative
state. These are serial host observations, not evidence of a grouped execution.

This is a concrete counterexample to the prior lease model's **pre-known
full-union acquisition at group start**: at the start of the first position,
the second route has not yet been published. The precomputed ledger can be
used as an offline route-union summary; it cannot be passed off as a causal
runtime schedule. It may be possible to acquire first-position/shared weights,
execute the route-producing prefix, then acquire the second expert and retain
the union, but the current source does not implement that schedule.

## What the checker does and does not prove

`causality.py` pins the archived core, host replay, router and staging sources,
validates both complete serial route traces against the separate publication
capture, and refuses source drift. Its symbolic gate distinguishes a known
non-EOS draft from the later target winner. The draft can motivate a modeled
second-expert transfer after route publication even before the target winner is
known. Once the first winner is resolved, a wrong draft or EOS causes the
modeled second transfer to be marked discarded. The **observed** serial
wrong-draft candidate's 20 select callbacks are counted independently; the
pre-winner transfer is hypothetical, not observed. At layer 4 the illustrative
modeled expert payload is 990,720 B for two distinct experts, excluding shared
weights and every other layer. The same-expert fixture counts one expert only
under the explicit assumption its first lease remains resident.

The checker has symbolic first-KV and first-shared markers to describe the
route-production preconditions. They are not an executable proof that the
second candidate's preceding layers or layer-specific causal KV are ready.
Consequently `evaluate_second`, second-target authorization, and full schedule
certification fail closed. It also refuses an unknown or EOS draft, premature
route publication/acquisition, and post-EOS continuation. It does not claim an
actual second draft/output was accepted or committed, and it cannot price all
wrong-draft work.

Source pins (SHA-256):

- archived `e2e_core.c`: `356680d05ca11b71482f0486b5a5d9fedfb84f8b1da5c02e9e911ee975111377`
- archived `e2e_core.h`: `f24569e60fd98fb46f330bcc67e483fc2a91b268aaa9e3cd9f7f8bae89efafa6`
- archived `host_engram_replay.c`: `0e0f5138b16fcf892a3727f9164309457f5189eb708eca8dc2389d6bbabf2f7c`
- archived `host_binding.h`: `e6ddb733b8f1776f2405c78429aaff97f8d1bab2fa9caa40ffeaab6967162382`
- archived `g3_trained_router.h`: `91ab939fd84b8575c3d6720f92c75ca8ae00a6ba98e1674a022f6b3a875cd7d8`
- repository `stage_trained_router.py`: `170ba83eaddccf9f935c9f589248fe6c6df6c11be65cc044945054f844cf98bb`
- instrumented local `verify.c`: `0facb33f20fe7a906ddecdd68634e67edba8cf4a076799706b32a05b8fc282dc`

The archive root is
`codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2/source/benchmarks/n64/e2e_decoder_v1/`.
The [serial publication log](causality-host-20261113.log) SHA-256 is
`e150ccc086ba6200f693aa1f47f8146d495dbce8c5ffe105952536f570b67d67`,
and the [symbolic gate output](causality-gates-20261113.json) SHA-256 is
`45cca0f914c4de559d6787b8499352cbe7949b217f8bf4031ecc210894fc7bec`.
The input selection log and its pin are in [LEASES.md](LEASES.md).

## Next executable step

Build an opt-in, host-owned resumable decoder adapter with explicit per-position
continuations. First stop a single actual `e_step` equivalent immediately after
the first shared pass and route publication, then resume and prove token, Q6
and logit CRCs, gates/routes, every KV byte, sampler/history and backend state
match an uninterrupted serial run. Only then attempt a two-position scheduler:
explicitly prove each earlier-position KV and each same-position prior layer
before starting its next pass, preserve the exact residual addition order, and
isolate/restore mutable backend and expert-pointer ownership. Exercise accepted,
wrong-first, EOS and context-boundary paths; count all discarded work. Derive
leases and Tick edges from those observed continuations, not from routes known
after a full serial replay. Until then the full-schedule API must fail closed.

Reproduce the CPU checks using the bank path documented in RESULT.md:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 codesign/two_position_host/run.py verify --bank <bank> --causality --timeout 120
PYTHONDONTWRITEBYTECODE=1 python3 codesign/two_position_host/causality.py codesign/two_position_host/lease-routes-20261113.log codesign/two_position_host/causality-host-20261113.log
PYTHONDONTWRITEBYTECODE=1 python3 codesign/two_position_host/test_causality.py
```
