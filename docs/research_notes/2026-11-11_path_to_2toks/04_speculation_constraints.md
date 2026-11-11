# Exact speculation: routing permits it; memory and scheduling remain unproved

Scope: source analysis of the currently staged champ16k integer runtime. No console access, model execution, training, or timing measurement was performed for this note. All byte bounds below are **ANALYTIC, UNVALIDATED** allocation or traffic arithmetic, not simulator timing predictions. Paths are relative to the Tensor64 repository unless absolute.

## The routing premise is different from `prev_token`

**The current `prev_token_early` route for token t+1 uses token t's hidden state after its first attention plus shared-FFN pass, before its first routed expert. It does not wait for token t's final hidden state.** The source explicitly distinguishes that mode from `prev_token`, whose final-hidden dependency would impose the stronger cross-token recurrence. See `experiments/t64_quality/moe_lookahead.py:1-24,75-87`; the former shifts the first resident-pass state by one position and describes it as route independent. `experiments/t64_quality/t64cs_hybrid.py:675-730` defers the first route until the shared FFN has produced that state.

The staged integer implementation agrees: `benchmarks/n64/g3_champ16k_runtime_v1/stage_trained_router.py:31-88` forms the next-route source as the pre-FFN residual plus saved shared output, only at group 0 / loop 0 / layer 0. The captured source used by the fast physical profile was independently checked at `/Volumes/NVM/Tensor64-Private/working/t64_gate_guest_fast_profile_v1/g5l2/source/benchmarks/n64/e2e_decoder_v1/e2e_core.c:318-338`; its contents were not copied into this repository. Tick represents publication after `p00.shared_retired` in `codesign/tick_e2e/g3_recipe.py:35-63`.

Consequently, **a final-layer routing dependency does not rule out exact layer-major verification of this model.** A prospective verifier can compute a fixed candidate prefix through the first attention/shared path, derive each following position's exact routes, and then evaluate those positions' selected experts. The first position uses the committed prefix's route state; at the start of a sequence it uses the learned default. Candidate inputs and Engram lookups must correspond to the same candidate prefix. Causal attention must expose only earlier positions, even if the implementation has already populated later KV rows. This is a logical schedule, not an implemented verifier or a performance result.

## Conditions for preserving the existing model exactly

A valid implementation needs all of the following; none requires a model architecture change in principle.

1. Retain or reconstruct the first-pass state needed to finish each candidate. The router source is residual plus shared output, but the executed residual update is residual plus **(shared output plus gated expert output)**. Reassociating those floating-point additions can change logit CRCs. Both FFNs consume the same normalized input, and the current runtime requantizes that saved input after the shared down projection overwrites the quantization scratch. See `stage_trained_router.py:31-88` and the captured core locator above.
2. Preserve exact router normalization, FP32 dot products, selected expert IDs, and gate probabilities, not just route IDs. `benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:1-49` uses the trained FP32 router and refuses a non-unique maximum rather than guessing a tie convention. A faster approximate router would be a model change.
3. Preserve physical-layer and loop order for each candidate, including shared-KV semantics. Training reuses a physical layer's first-loop KV in its later loop (`t64cs_hybrid.py:675-730`). The integer core stores KV only on the first loop and attends through the current position. Executing all candidate positions at a given causal stage is possible; treating later-loop KV as a fresh independently computed cache is not equivalent.
4. Verify target selections sequentially over the committed/accepted prefix, even if target logits were computed together. The target sampler is deterministic Q6 ranking with a persistent seen-token bitset, not a stochastic sampler. Its exact ranking is unseen `130*q`, seen-positive `100*q`, seen-nonpositive `169*q`, with lowest token ID on ties. Selection is pure and the winner is observed only after commitment. Future wrong-prefix logits must be discarded at the first mismatch. See `benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.h:7-24` and its `.c` implementation.
5. Roll back all speculative state, including position/frontier, routes and gates, sampler seen bits, KV validity, backend Engram/token bookkeeping, and ring/PI ownership. A scratch seen bitmap or a log of newly set bits works; blindly clearing every rejected token's bit fails when that token was already present in the committed prompt. EOS and the context boundary must terminate or shorten the block exactly as in serial decoding.

The current captured core rejects a step at or beyond its fixed resident context limit and stores causal int8 K/V plus FP32 scales. Append-only speculative KV can reuse uncommitted cache positions and roll back the valid frontier, provided attention masks invalid rows and the overwrite path preserves packed-layout/tail correctness. A full cache copy is not inherently required. Near the fixed context limit, shorten the speculative block or use serial fallback. Any future circular-window implementation that overwrites valid history needs an undo mechanism; this note assumes the current fixed window. See the captured `e2e_core.c:183-213,255-299` and `e2e_core.h:30-35,84-106` at the same private source root.

## The two-loop expert union is the important memory constraint

The existing ring holds one selected expert alongside each physical layer's shared weights, and retains that layer's load through both loops. It does not fetch an independent expert bank per virtual pass. `benchmarks/n64/heldout_x5_v6/x5v6_ring_sched.h:21,42-81` defines three slots, one load ID per token/group/layer, and retirement only after the last loop. `x5v6_main.c:94,554-588` keeps a single route ID per slot and fetches the corresponding expert; `scripts/build_heldout_x5_v6.py:525-538` sizes the ring accordingly.

If candidate positions select different experts for a layer, overwriting that slot's expert while completing the first loop loses the earlier expert that its candidate still needs in the second loop. A claim of one fetch per expert union must therefore retain the union over the complete two-layer/two-loop group, or demonstrate another exact schedule and charge every refetch. Grouping only the first-loop expert operations is insufficient.

Using the current per-layer shared prefix of 883,328 B and selected expert of 495,360 B gives the following calculated payload bounds. These omit alignment/allocator metadata, extra activations, DMA ownership, router/input/head traffic, SD traffic, and time. They do not prove a complete allocation fits.

| Candidate positions M | Maximum distinct experts per physical layer | Two-layer group retained payload | Current three-slot payload | Payload slack against those slots |
|---|---:|---:|---:|---:|
| 2 | 2 | 3,748,096 B | 4,136,064 B | +387,968 B |
| 4 | 4 | 5,729,536 B | 4,136,064 B | -1,593,472 B |

For M=2, repacking the third slot could accommodate the worst-case group weight union on payload arithmetic alone. That sacrifices the current ahead-prefetch slot and requires new packing, leases, and scheduling. It must be priced by a new causal Tick scenario before assigning any speedup. For M=4, the maximum distinct-route union exceeds the current ring payload; compression, additional memory, refetch, or a lower-depth fallback is required. Favorable route collisions can reduce either union, but route locality must come from actual current-model traces, not an independent-uniform assumption.

Across all ten physical layers, fetching each union exactly once gives chain-only bytes between 13,786,880 B (all candidate positions share each layer's expert) and 18,740,480 B for M=2, or up to 28,647,680 B for M=4. These are per verification batch, before input/head/router/Engram traffic and rejection waste. Do not divide serial token time by M: compute still repeats per candidate, accepted-token yield varies, and the schedule/memory changes can remove overlap.

Other useful allocation arithmetic from the captured state shape: each additional/overwritten KV position represents 2,560 B of K/V codes plus 160 B of scales, totaling 2,720 B; each FP32 width-512 vector is 2,048 B; ten route IDs and gate values total 50 B before padding; a sampler seen bitmap is 2,048 B. The brief's 16,016 B free plus the proposed 3,584 B scratch cut is 19,600 B. Candidate state needs several live vectors or recomputation, and backend buffers also matter, so those values alone do not establish a verifier fit. Reusing unused resident KV positions does not consume that free space again.

## Existing studies do not settle execution cost or exactness

`codesign/event_sim/multi_position_v1.py:276-335` prices layerwise expert unions from supplied routes, otherwise an independent-uniform expected union. It is an older analytical/event-sim screen with a different PI rate; it is not a production M-position Tick dependency graph or a memory proof. Do not import its milliseconds into the current Tick plan. `docs/research_notes/tick_multi_position_preregister_v1.md:60-78` explicitly lists missing accept/commit/reject work, KV rollback, multi-position activation lifetimes, RDRAM ownership, and production M>1 calibration. The Dory acceptance replay in `docs/research_notes/2026-10-27_spec_decode_acceptance_replay_host_v1.md` is not a champ16k batched verifier.

**First experiment for this branch:** implement an opt-in two-position host C verifier/reference scheduler using the unchanged integer kernels and trained router, with a measured maximum-live-byte ledger and explicit weight-load/lease trace. Compare it against serial current-target execution for same-route and distinct-route candidates, first/second-position rejection, repeated seen tokens, EOS, and the resident-context boundary. Require token IDs, Q6/logit CRCs, router IDs/gates, committed KV and sampler state to agree, including the first serial step after rollback. Do not accept aggregate acceptance rate as a substitute for these checks. Then feed the proven causal graph, actual expert unions, memory lifetimes and rejection traces into new opt-in Tick files; only after that should console throughput be measured. This experiment is proposed, not launched here. It resolves whether useful two-position reuse survives exact state and ring constraints without spending a GPU training run.

## Reproduce the byte arithmetic and source checks

Run from `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
python3 - <<'PY'
s, e = 883328, 495360
capacity = 3 * (s + e)
for m in (2, 4):
    group = 2 * s + 2 * m * e
    print(m, 'group', group, 'slots', capacity, 'slack', capacity-group,
          'chain_max', 10*(s+m*e))
print('chain_min', 10*(s+e))
print('KV', 10*2*64*2 + 10*2*2*4, 'vector', 512*4,
      'routes_gates', 10*(1+4), 'seen', 16384//8, 'free_plus_cut', 16016+3584)
PY
rg -n -m 20 'prev_token_early|first resident|shift' experiments/t64_quality/moe_lookahead.py
sed -n '31,88p' benchmarks/n64/g3_champ16k_runtime_v1/stage_trained_router.py
sed -n '7,24p' benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.h
sed -n '42,81p' benchmarks/n64/heldout_x5_v6/x5v6_ring_sched.h
```
