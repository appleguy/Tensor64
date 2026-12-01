# SCO-176 N4 — Decoder state transaction and rollover result

**HOST / ANALYTIC; synthetic; UNCLEAN. 2026-10-29. No independent review.**

The bounded FP32 transaction reference **passes** the recorded exactness cases.
The implemented full-snapshot buffering policy is **REJECTED for the strict N64
tier**: at Arch-A trunk/head dimensions, peak extra transaction payload is
**17,596,520 B**, before committed live state, model weights or execution scratch.
This is a usable CPU oracle and a deployment-policy falsifier, not certification
of production speculative decoding.

## Delivered implementation and evidence

Proof/code/evidence commit: **`c473155`** in the Paperclip workspace. Only
`novel_n4_state_transactions/` was committed. Canonical project source was read
only; canonical HEAD observed after verification was
`36535959556f294ff1246cb8a17dab60f9d9fb89`. File SHA-256 pins in both primary result
files are authoritative under concurrent commits; verification found every pinned
input unchanged. `deliverable-hashes.json` pins the delivered files and full proof
commit. The final issue report also records the report-packaging commit.

* `ABI.md`: frozen numerical, ownership, context and transaction contract.
* `decoder.py`: real T64CSHybrid module/weight operators with a step-major,
  multi-position causal graph and explicit begin/accept-prefix/repair/commit/abort.
* `run_fixtures.py`, `reset_checks.py`, `canonical_state_checks.py`: runnable CPU
  differential cases, reset checks and independent canonical-state captures.
* `results.json`, `arch-width-results.json`, `reset-results.json`: per-case target
  and draft state hashes, candidate-position hashes, next serial output hashes,
  accepted lengths and logical copies/bytes.
* `reproduce.py` and six `repro-*.json`: minimal deterministic negative controls.
* `memory_analysis.py`, `memory-analysis.json`: explicitly labelled byte hypotheses.
* `verify_delivery.py`, `verification.json`: source/result integrity and counts.

The canonical inputs were the requested hybrid, lookahead, Engram-v2, Arch-A JSON,
legacy e2e simulator, acceptance replay and toy MTP proof, plus `model.py`,
`blobfmt.py` and the supplied strict-memory ledger. The existing Dory acceptance
replay and toy MTP verifier were read as evidence, not substituted for this graph.
No private corpus, tokenizer text, checkpoint, teacher or lockbox was accessed.

## State ownership and causal policy

| Component | Owner and rollback rule |
|---|---|
| Post-RoPE K and unrotated V | FP32 ring per group/physical layer when loop sharing is enabled; otherwise per group/loop/layer. Loop zero alone produces shared K/V. Keep all original slots until accepted deltas are selected. |
| Position and eviction | Absolute document position; slot = position mod 256. Each query sees itself and at most 255 predecessors. Eviction preserves the previously contextualized K/V. Position never rebases at rollover. |
| Previous-token early source | Normalized global step-zero resident attention + shared FFN, before MoE and Engram. Shift within the block; carry the last committed vector across transactions. Learned default only at document start. |
| Routes/gates | Per-layer reuse is within each token across loops. Each group has distinct ownership. Capture the last routes and raw top-one probabilities in state. |
| Expert ownership | Immutable canonical CPU weights and synchronous logical two-slot LRU tags per physical block, including content fingerprints. Replay accesses in token/step order; discard suffix tags on rollback. This does not test DMA or physical cache coherence. |
| Engram history | Two preceding token IDs with vocabulary sentinel, independent of KV eviction; canonical prime-adjusted hashing and nonzero synthetic V projection. Last row IDs are observable state. Eval tables do not mutate. |
| Final hidden/logits | Capture final normalized hidden and last logits. Final hidden is diagnostic state for Arch A; early carry is its causal route source. |
| Draft | A complete independent decoder state, using synthetic weights/proposals. The full-width test shares immutable weights only; target and draft states remain separate. No claim about an actual trained MTP drafter. |
| Candidates | Full candidate logits, proposal IDs and per-position deltas belong to the transaction; release them on commit or abort. Greedy first-maximum tie convention; no sampler RNG exists. |
| Document/EOS | Epoch increments and all rings/history/carries reset at a document boundary. EOS ends at the first accepted EOS or repair EOS; subsequent feed is rejected until reset. |

`begin` snapshots both states and scores a block without mutating committed data.
`accept_prefix` verifies the greedy prefix and reconstructs state from the original
snapshot plus only accepted deltas. `repair` computes the first rejected target
greedy token on that restored prefix in both lanes. `commit` publishes both states
together. All-accept commits M tokens without a bonus. `abort` discards every
speculative effect. Invalid lifecycle transitions and repeated abort/retry are
checked. This is a synchronous CPU transaction; asynchronous observers are outside
the ABI.

N1's contract was initially absent, then read and pinned when available. Its exact
sentinel/hash, loop-zero K/V, token-local route reuse and first-maximum conventions
are reused. N1 explicitly leaves the full student's deployed cache-state ABI
unbound. This work does not silently turn legacy Q6/INT8 arithmetic into that ABI.

## Recorded verification

All transaction/serial tensor payloads and metadata are **byte exact**, including
every physical ring slot and both target/draft states. Next serial logits/state
are checked after each transaction; terminal states instead must reject feed and
retain identical last logits. Candidate block prefixes are compared against
independent one-position execution, including rejected suffix positions before
EOS.

| Fixture | Case records | Candidate-prefix state comparisons |
|---|---:|---:|
| Arch-A control graph, reduced widths | 337 | 2,698 |
| Unshared KV, per-step top-two routes, unequal group loops, nonzero loop injection and headwise attention gate | 96 | 1,000 |
| Current-token routing | 96 | 1,000 |
| Actual Arch-A trunk/router/rank-128 head dimensions, reduced table rows | 77 | 800 |
| All-width reset/EOS and canonical post-commit checks | 12 | 68 |
| **Total** | **618** | **5,566** |

These are case records, including four combined reset/protocol records, not an
exhaustive enumeration of all token strings. The actual-width test retains d=512,
8 query heads, 2 KV heads, width 64, five groups, two physical layers/group, two
loops, ten experts, shared/expert widths 704/640, vocabulary 16,384 and rank 128.
Its only configured dimensional reduction is Engram table rows to 127/251;
Engram head count/width and projection dimensions remain actual. The reduced
Arch-A graph retains all 20 effective steps. Every seed/config is in the result.

For M=1/2/4/8, cases force every first-rejection position, zero accept and all
accept. Primary prefix lengths are 1, 7, 248, 255, 256, 257, 264 and 520; later
positions include multiple ring laps and RoPE extension beyond its 512-position
cache. A chained 24-transaction sequence crosses eviction boundaries. Three
abort/retry attempts per width/prefix include accept/repair before abort. EOS
accept/repair and all-width resets after a full ring and after EOS are covered.

Before eviction, **44** canonical output/route checks pass: logits/probabilities
use pre-frozen FP32 `atol=2e-5, rtol=2e-5`; route IDs and greedy IDs are exact.
Fourteen additional independent canonical runs capture **259** K/V, early-carry,
final-hidden and logit components, with maximum absolute difference
**2.2649765014648438e-6**. Differing full-prefix GEMM/SDPA shapes are diagnostic
comparisons under that tolerance; they are not byte-exact deployment claims.
Transaction-versus-serial comparisons never use these tolerances.

**Zero unexpected state/output mismatches.** The verifier rehashed all pinned
sources and parsed every delivered Python file. Raw command output is in the
`*-run.log` files and `verification.json`.

## Falsifiers and minimal reproductions

Each broken-state variant differs in post-state and in the next serial logits.
Any such difference rejects the variant, even if greedy ID happens to stay equal.

| Mutant | Prefix | Next-logit max absolute difference | Verdict |
|---|---:|---:|---|
| Forget previous early source | 7 | 1.5815021470189095e-7 | REJECT |
| Forget Engram history | 7 | 2.1820073015987873e-5 | REJECT |
| Rebase RoPE at rollover | 256 | 5.541369318962097e-8 | REJECT |
| Alias group cache owners | 256 | 7.022172212600708e-7 | REJECT |
| Metadata-only rollback, M=2, zero accept | 256 | 4.423782229423523e-9 | REJECT |

The last reproducer writes two speculative positions into a full ring, restores
metadata but leaves overwritten slots, then repairs the first token. M=1 repair
can hide this bug by overwriting its only damaged slot; M=2 exposes the second
slot and propagation through deeper states. This small difference is still a
hard failure under the exact transaction contract.

Run any receipt's matching command from `README.md`; for example:

```sh
PYTHONDONTWRITEBYTECODE=1 .sco140-venv/bin/python novel_n4_state_transactions/reproduce.py --fault metadata_only_rollback_M2_zero_accept
```

A sixth control shows cropped-prefix recomputation at 257 positions differs from
cached sliding-window semantics: max logit difference **3.6293640732765198e-6**.
It is explicitly **NOT A REFERENCE**. The legacy e2e source has fixed CTX=128 and
no eviction; `legacy-boundary.json` records its first out-of-bounds store. It
cannot certify the requested 256 rollover.

## HOST payload and ANALYTIC memory decision

| Fixture | Snapshot pair peak | Candidate deltas peak | Extra transaction peak | Maximum logical tensor copies / copied payload |
|---|---:|---:|---:|---:|
| Reduced Arch-A | 657,892 B | 35,840 B | 2,014,028 B | 1,000 / 2,040,160 B |
| Actual trunk/head dimensions | 5,383,648 B | 1,284,928 B | **17,596,520 B** | 1,000 / 18,871,680 B |

These are retained tensor payload plus declared compact metadata, not measured
RSS, Python overhead, allocator peak or all execution scratch. Repair temporarily
holds the original snapshot, accepted-prefix state and replacement state alongside
candidate/repair deltas. Committed live states are additional. Copies are logical
snapshot/delta operations; internal GEMM, concatenation and allocator copies are
excluded. The result is HOST accounting, never N64 time or whole-model fit.

Arch A has ten shared-loop cache owners and 2,560 K/V values/position. One FP32
256-position K/V ring set is **2,621,440 B**. For target plus same-geometry draft,
the implemented repair policy needs **15,912,960 B of extra K/V payload alone at
M=8**. That exceeds the entire **7,597,480 B** strict tier before other state, so
the **full-snapshot policy is rejected** independently of model-placement details.
Even a hypothetical FP16 version has 7,956,480 B of extra ring/delta payload alone.

Under an explicitly unproven INT8 + FP32 per-head-scale hypothesis, the analogous
extra K/V figure is 4,226,880 B; a one-lane eight-position overlay or undo journal
is 21,760 B of K/V alone. These are arithmetic alternatives, not implemented or
qualified policies. The supplied closest 256-context scenario already exceeds the
strict budget by **369,136 B before unresolved terms**, and proves no positive
spare live memory. No journal size establishes fit without a complete candidate
map and allocation lifetime proof.

## Commands, limits and next step

`README.md` gives exact commands for the primary suite, actual-width suite,
all-width reset checks, canonical-state checks, byte analysis, negative controls
and read-only verification. Runs used CPU PyTorch **2.8.0**, Python **3.9.6**, one
intra-op/inter-op thread and deterministic algorithms. There was no GPU/MPS,
training, scoring, console/SC64 lock, ROM/upload, firmware/power change or spend.
No reviewer agent was used. Deliverables stay in the owned workspace and issue
documents; no file attachment upload was performed.

Residuals / what this does **not** show: synthetic deterministic weights/IDs;
reduced Engram rows; no trained-model, useful-generation, acceptance-rate or
quality evidence; no clean-data claim; no full packed Q6/INT8 state ABI, packed
Engram INT4 consumer or device rounding parity; no production batched GEMM speed;
no asynchronous expert/SD/PI DMA/cache correctness; no real MTP draft model; no
whole-model fit or physical N64 timing. Final-hidden `prev_token` Jacobi routing
is explicitly unsupported by this adapter and is not Arch A's routing mode.

**Exact next step:** retain this implementation as the CPU oracle; replace full
snapshots with an immutable base plus bounded per-position overlays (or a complete
old-slot undo journal), binding every state representation to N1's finalized
packed ABI. Rerun the identical 618-case set and all five falsifiers, then charge
the resulting peak live bytes against a complete, candidate-pinned memory ledger.
Until both exactness and spare-memory checks pass, do not promote that buffering
policy. Physical execution remains outside SCO-176.


## Manual skill-loading follow-up and wiki handoff (2026-10-29)

Applied the manual-loading instruction from [SCO-172](/SCO/issues/SCO-172).
Read `/Volumes/NVM/n64-research/skills/MANUAL_LOADING.md` and the following nine
`SKILL.md` files in full, by their absolute paths, in this continuation. All paths
were readable. `manual-skill-receipt.json` records their SHA-256 hashes, the map
hash, corpus revision, verification result, skip reasons and remaining limits.
This receipt shows manual reference access; it is not an automatic skill-discovery
or launcher receipt. The map now has **56** packages, including the physical-console
reference, and manual loading remains in force until the complete launch proof
required by [SCO-162](/SCO/issues/SCO-162) is posted.

| Manually loaded skill | Absolute path | Use in this follow-up |
|---|---|---|
| `n64-corpus-navigation` | `/Volumes/NVM/n64-research/skills/n64-corpus-navigation/SKILL.md` | Corpus entry points and evidence classes |
| `n64-platform-overview` | `/Volumes/NVM/n64-research/skills/n64-platform-overview/SKILL.md` | Memory-domain orientation |
| `n64-reference-research` | `/Volumes/NVM/Paperclip/instances/main/skills/55cef09f-ec08-4e71-8e7f-2afb4a912ce8/import-staging-sco125-n64-reference-research-009e046a73f5/SKILL.md` | Local corpus provenance |
| `n64-reference` | `/Volumes/NVM/AI_Coding_Projects/zagent/experiments/opencode/skills/n64-reference/SKILL.md` | Reference routing; current workspace instructions override legacy workflow |
| `n64-corpus-retrieval` | `/Volumes/NVM/n64-research/skills/n64-corpus-retrieval/SKILL.md` | Manifest metadata; no retrieval service or private store used |
| `tensor64-codesign` | `/Volumes/NVM/n64-research/skills/tensor64-codesign/SKILL.md` | Separate HOST correctness and ANALYTIC memory from physical/quality claims |
| `t64-ml-research` | `/Volumes/NVM/Paperclip/instances/main/skills/55cef09f-ec08-4e71-8e7f-2afb4a912ce8/import-staging-sco125-t64-ml-research-b38081c0f3cd/SKILL.md` | Read for routing only; no new paper, training or literature work |
| `n64-rdram-floorplan-codesign` | `/Volumes/NVM/Paperclip/instances/main/skills/55cef09f-ec08-4e71-8e7f-2afb4a912ce8/import-staging-sco125-n64-rdram-floorplan-codesign-9bfe584f0031/SKILL.md` | Capacity versus strict-policy budget; payload does not establish whole-model fit |
| `tensor64-branch-workflow` | `/Volumes/NVM/AI_Coding_Projects/zagent/experiments/opencode/skills/tensor64-branch-workflow/SKILL.md` | Read before commit; current workspace-only ownership supersedes historical agent/qwen topology |

Corpus entry points checked: `AGENTS.md`, `README.md`,
`n64-reference/RESEARCH_MAP.md`, relevant index/coverage/open-question and
Tensor64-findings entries, selected `SOURCES.json` metadata, the evidence contract
and Tensor64 ramp-up. Corpus revision is pinned in the receipt; corpus files were
not changed. Current Paperclip assignment and workspace rules govern ownership.
Historical branch, startup, approval and queue procedures in reference skills
do not replace them.

Intentionally skipped console, hardware-in-the-loop, SummerCart64, physical
measurement, ROM/emulator, device DMA/cache/RSP/PI/RI, training and unrelated
graphics/audio/accessory workflows: this continuation checks a completed HOST
report and does not plan, route, execute or review physical-console work. The
Falcon exact-output skill is also outside this decoder task. The machine-learning
library skill was read for routing only; no new paper or training research was
needed. No extra authority is inferred from any skill.

The read-only delivery verifier passed again: all 29 previously delivered file
hashes matched, pinned model inputs were unchanged, and the saved evidence still
verifies 618 case records, 5,566 candidate-prefix comparisons, 44 canonical
output/route checks, 259 canonical state components, five detected broken-state
variants and zero unexpected mismatches. The decoder fixtures were not rerun.
The implementation, numerical contract, UNCLEAN residuals, snapshot-policy
rejection and exact next step above are unchanged.

Plain-language summary for the Wiki Maintainer: N4 checks whether speculative
decoding (trying several proposed tokens at once) can discard rejected tokens
and keep exactly the same model memory and next prediction as processing one
token at a time. The synthetic CPU proof passes its saved cases, including
rollover of the 256-token context window. Its 32-bit floating-point snapshot
method needs 17,596,520 extra bytes, so that buffering method is rejected against
the strict 7,597,480-byte policy budget. This does not establish generation
quality, deployment arithmetic, whole-model memory fit or console speed.

File under `/Volumes/NVM/Paperclip/knowledge/wiki/projects/tensor64/` through
the Wiki Maintainer. Evidence pointers: [this task report](/SCO/issues/SCO-176#document-report),
proof commit `c4731554c7dc3303622678acb1e70fa5acc0d1ea`,
`ABI.md`, `results.json`, `arch-width-results.json`, `verification.json`,
`memory-analysis.json`, the `repro-*.json` controls and `manual-skill-receipt.json`
in `novel_n4_state_transactions/`. No direct wiki edit or corpus contribution is
needed for this documentation-only follow-up.
