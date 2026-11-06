# N5 — Joint acceptance, expert traffic and route deadlines

**HOST execution / SIM payload accounting; UNCLEAN. No target-student acceptance measurement exists.**

HOST means execution on the host computer; SIM means simulated accounting. N5 is this joint-trace task; N4 is the preceding transaction-correctness task. A transaction tentatively evaluates proposed tokens, then commits only the accepted prefix and any required correction. Mixture-of-experts (MoE) selects a small weight bank for each input; Engram is the model's indexed lookup-table component. M denotes the maximum proposal count. FP32 denotes 32-bit floating-point arithmetic.

The tested adapter is delivered, including a bridge to the now-available [N4 transaction oracle](/SCO/issues/SCO-176#document-report). Twenty scalar instrumentation tests pass. The N4 bridge passes 76 CPU cases over M=1/2/4/8 with every rejection position and all-accept: candidate-prefix, committed target/draft state and next serial output comparisons have zero unexpected mismatches. Synthetic wrong-bank and premature-route controls fail as required. These are controlled fixtures, not trained acceptance or useful-generation evidence.

No proposed policy is promoted for speed or deployment. Any byte-only survivor still inherits N4’s rejected full-snapshot buffering policy. The required trained Arch A checkpoint has not been identified in the inspected current source manifests; its `final.pt`/`latest.pt` hashes are null. This task did not read training data, lockbox material or private prompt/continuation text, and did not run GPU/MPS, training, teacher scoring, console/SC64, remote jobs or spend.

## Delivered files and provenance

All writes are under `/Volumes/NVM/Paperclip/workspaces/tensor64/novel_n5_joint_acceptance/`. Canonical Tensor64 was read only. Shared-tree status was captured before and after; unrelated changes were preserved. Commits contain only owned paths:

- `c47f56bd22b067f9db832d5705230abc8973e507`: scalar trace adapter, schema, fixtures, tests and result tables.
- `f7b47c59b495aa6ad1d0f07bbfc20603d6e2eee6`: N4 transaction bridge, finite copied expert banks, paired policy-matched serial results and negative controls.
- The report-packaging commit and uploaded bundle hash are recorded in the saved issue document’s delivery receipt.

Primary files: `joint_trace.py`, `fixtures.py`, `test_joint_trace.py`, `trace.schema.json`; `n4_adapter.py`, `n4_trace.schema.json`; `README.md`; full `results_n4/results.json`, `results_n4/summary.json`, `results_n4/tables.md`; both `results_small/` and `results_source_geometry/` contain all trace/schedule JSONs, per-width tables and live-buffer tables. Full generated traces are in the downloadable bundle, not Git. `artifact_manifest.json` pins 305 artifact files, including source, tests, every trace and every schedule. Its SHA-256 is `64c168475178841544cebae55261abeb0678e5a6332115576bf0cca52859e35b`. The bundle additionally includes this final report and recovery verification; its `package_manifest.json` lists the packaged bytes. Reproduction of the N4 branch requires the separately pinned N4 workspace and canonical model source; those dependencies are not copied into this bundle.

Canonical HEAD was initially `e06dc0dbdccdfb2c32d368357a7179e915cb976c` and moved concurrently to `36535959556f294ff1246cb8a17dab60f9d9fb89`. Eleven source-file hashes remained unchanged between the recorded source snapshot and recheck; `evidence/source_manifest.json` and `source_recheck.json` are authoritative. N4 `decoder.py` is pinned at `a47e195fc07137a7c350354ff13adc5578a2f2d6fe44770550f8f910806ad216`; the reused report revision is `3bd2958b-f71a-4eb6-8d8d-fe677e714a5c`.

## N4 policy and same-trace comparison

N4 became available during final checks and is reused directly. Its all-accept transaction commits M tokens without a bonus. On rejection, it restores the accepted prefix and computes a separate repair row. The trace charges that repair input, expert work, Engram requests and head. The first proposal is compared with already committed logits. No free bonus or deferred-anchor assumption is imported from the earlier scalar suite.

The bridge retains N4’s actual 20-step group/loop graph, CPU FP32 row kernels, raw router gates, token-local loop route reuse, Engram indices and complete transaction state. It uses synthetic seed 176 and reduced dimensions d=32, vocabulary=67, head rank=8 and small Engram tables; these are not the trained target. Prompt length is seven invented integer tokens. Full-width/256-rollover claims are limited to N4’s separately recorded evidence and are not repeated as N5 measurements.

For each forced proposal block, all four schedules use the same proposals. Finite execution computes expert results from copied CPU weight matrices in one/two global slots; replacement evicts before allocation. Stable expert sorting restores original position order before the next layer. Target candidate prefixes are checked against unmodified N4 one-row execution, followed by both committed states and next serial logits. The 76 cases include 400 candidate-prefix comparisons. A wrong-bank mutant changes logits by up to 1.5113851986825466e-05 and is rejected; premature expert use is rejected before a route exists.

Byte totals are the exact sum of observed events multiplied by declared plan §6d payload sizes: 495,360 B/expert bank, 875,136 B/shared physical block, 1,089,792 B/head, 272 B/input row and 512 B/Engram request. Actual routes and all 20 expert invocations per token are captured, including loop reuse. The reduced model is resident FP32 on the host, so these packed full-shape transfer amounts are **SIM counterfactuals**, not measured transfers. Target traffic is counted; drafter forward traffic, prefill, internal RDRAM and SP-DMA are unpriced, not zero.

The serial comparator consumes exactly the same committed outputs, with the **same cache capacities as each tested policy**, cold per token. Candidate caches are cold at verification and cleared on repair. This prevents ordinary per-token loop-cache savings from being credited to speculative acceptance. Ratios always divide total candidate-plus-repair bytes by the matching total committed outputs, and compare with the same denominator on serial. No multiplication of independently averaged acceptance and union statistics occurs.

### N4-bound per-width bytes per committed output

Each all-accept cell is one forced trace with M proposal slots, M verifier input rows, M accepted/committed outputs and zero correction/bonus tokens. Absolute values below are SIM bytes per output; different policy serial denominators reflect different resident/staging capacity.

| M | No regroup | Ideal regroup | Finite 2 rows / 1 bank | Finite 4 rows / 2 banks |
|---:|---:|---:|---:|---:|
| 1 | 19,752,720 | 14,799,120 | 28,504,080 | 23,550,480 |
| 2 | 14,832,144 | 9,630,864 | 18,712,464 | 18,712,464 |
| 4 | 12,371,856 | 4,817,616 | 16,483,344 | 9,358,416 |
| 8 | 11,141,712 | 2,410,992 | 15,368,784 | 7,624,656 |
| Matched serial | 19,752,720 | 14,799,120 | 28,504,080 | 23,550,480 |

M=1 all-accept equals matched serial under every policy and therefore fails the strict byte-improvement criterion. At M=8 full accept, the finite ratios are 0.539178 and 0.323758. These constructed cases do not estimate their probability of occurring.

For zero acceptance at M=8, each policy executes eight candidate rows plus one repair, emits one correction and no bonus, and is rejected:

| Policy | Total bytes / 1 committed output | Ratio to matched serial |
|---|---:|---:|
| no_regroup | 108,886,416 | 5.512477 |
| ideal_regroup | 38,049,936 | 2.571094 |
| finite_w2_c1 | 150,463,632 | 5.278670 |
| finite_w4_c2 | 92,473,488 | 3.926607 |

All intermediate first-rejection cases, exact numerator/denominator counts, expert unions/reloads, input rows, Engram requests, state hashes and per-event route availability are in `results_n4/tables.md` and the raw result JSON. These forced cases must not be averaged into a claimed acceptance rate.

### Live buffers and route deadlines

| M | HOST maximum extra N4 transaction payload, both lanes | HOST finite one-bank payload | HOST finite two-bank payload |
|---:|---:|---:|---:|
| 1 | 1,982,700 | 15,360 | 30,720 |
| 2 | 1,987,184 | 15,360 | 30,720 |
| 4 | 1,996,152 | 15,360 | 30,720 |
| 8 | 2,014,088 | 15,360 | 30,720 |

Committed target/draft state is additional (up to 657,912 B in these reduced fixtures). HOST numbers are logical tensor payload, not RSS/allocator or all scratch. SIM source-sized staging is reported separately for every case; do not add independent peaks and call the sum a measured simultaneous peak. The scalar live tables do compute a simultaneous event-lifetime maximum, but their sizes and base residency are assumptions. Neither table is a complete trained-student RDRAM map.

N4’s actual-trunk/head run records **17,596,520 B extra full-snapshot transaction payload**, before committed state, weights and scratch. N5 preserves N4’s strict-tier rejection. Finite expert slots do not fix that snapshot policy; a validated bounded overlay/undo implementation and complete candidate memory map are still needed.

Route readiness is attached to the same verify step and physical bank as every expert request. N4’s bridge records the actual router-call completion; loop reuses retain their original readiness. The scalar graph also independently tests current, early-layer, previous-final-token and previous-early-token dependencies. Every load/consumer requires a released route; a proposed unavailable-route schedule is rejected. Event ordinals and logical lead counts are measured HOST ordering, **not cycles**. Physical deadline fields remain null because no transfer/compute service durations or device schedule were measured. Byte savings do not prove deadline feasibility or speed.

## Controlled counterexamples and sparse tails

The supplementary scalar suite executes six public deterministic fixture types, M=1/2/4/8 and four schedules: 96 main scenarios plus 16 routing-mode scenarios for each of two geometries (224 runs). Every main run conserves 33 committed outputs and includes proposal/reached/accepted counts. The suite uses an explicit-bonus convention: K proposals cause K+1 verifier rows, and an output cap may suppress the bonus without refunding executed work. It is kept separate from N4’s no-bonus ABI.

- High acceptance / low reuse: M=8 runs have four verifies, 32 proposed slots, 30 accepted tokens, three emitted bonuses, 36 evaluated rows and 33 outputs. Unique experts have no per-layer union savings within a step; any improvement comes from other reuse.
- Low acceptance / high reuse: M=8 runs have 33 verifies, 264 proposals, zero accepted tokens, 33 corrections, 297 rows and 33 outputs. With plan-sized payloads, even ideal regrouping is **1.002361× serial bytes/output** and is rejected.
- Holding the high-accept/high-reuse fixture’s IDs constant while changing route readiness to `prev_token` takes finite two-row/one-bank traffic from **0.606204× to 1.026534×** serial and changes the verdict to reject. This is a causal scheduling counterexample, not evidence for a trained route mode; N4 does not implement final-hidden `prev_token`.
- Alternating bank IDs expose finite reloads greater than union cardinality. Empty draft, every rejection position, EOS, output-budget truncation, source-sized serial identity and incorrect-state/output controls are tested.

The M=8 full-accept scalar fixture reaches its deepest slot only three times after end-budget truncation. Zero-accept fixtures never reach it. Per-position JSONs retain every denominator and mark fewer than 30 reaches as sparse; no confidence interval or population acceptance estimate is warranted. N4’s every-rejection fixtures are deliberately selected cases, so even larger counts would not make them acceptance statistics.

## Measured versus assumed

| Quantity | HOST measured / checked | Assumed or missing |
|---|---|---|
| Acceptance and outputs | Exact forced-prefix, correction, bonus and output counts | No trained target acceptance distribution; no quality inference |
| N4 routes and Engram | Actual IDs from canonical operators on synthetic parameters, per effective step | Trained routing, table requests and realistic proposal policy |
| Staging | Actual copied expert banks, exact functional equality, load/reload events | Shared/head/Engram external staging and hardware cache behavior |
| Payload | Exact event totals multiplied by explicit sizes | Packed source geometry is a SIM assumption; no actual PI/SD traffic capture |
| Live state | N4 tensor-payload meter and actual expert-copy payload | Whole model, allocator, stack, video, DMA concurrency and packed state ABI |
| Deadlines | Causal readiness and consumer order; illegal request rejected | Physical transfer/compute durations and elapsed deadline margins |

## Missing artifact and exact next work

The named target is **Arch A / Lightning-16K CE control seed 1996**, MoE + Engram v2, d=512, five groups × two physical layers × two loops, rank-128 untied head, top-one `prev_token_early` routing. The source run manifest names `E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\final.pt` (or an explicitly frozen `latest.pt`) but publishes neither a checkpoint hash nor a usable CPU evaluation artifact. The Global-mass 16K tokenizer pin is `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`. No missing trained tensor was replaced by the sealed 64-vocabulary scorer, random weights or teacher results.

Next input from the student producer: provide that trained checkpoint with SHA-256, exact full config/source/quantization settings and tokenizer bytes, plus a public non-training, non-lockbox evaluation manifest and target-compatible proposal generator. Bind them to this N4 no-bonus bridge, run one bounded CPU joint trace against serial generation, and retain the source receipt’s UNCLEAN residuals. The current bridge deliberately creates synthetic parameters; loading trained parameters and restoring the full dimensions remain explicit next implementation work. Independently, N4’s state-memory owner must qualify a bounded snapshot replacement before deployment-policy promotion. The task’s allowed tested-adapter fallback is complete without waiting for those artifacts.

The older Dory note remains only a Dory prompt-lookup baseline: it reports 1.276 outputs/verify for its best setting, with no corresponding student expert trace. N5 does not reuse its prompts, continuation tokens, acceptance statistics or model as target-student evidence. The public evaluation manifest also contains locked views; no benchmark items were opened or scored here.

UNCLEAN residuals retained: exact opaque-ID/file-byte checks only; no semantic/near-duplicate checks; source checker does not establish rights or independent acceptance; legacy 178 train and four validation hits remain unmapped; 297 train and two selection lexical candidates are excluded but not independently dispositioned; no source-family or SFT all-turn scan; named validation arrays in the student receipt are byte-identical across domains. Synthetic fixture construction avoids using those data but does not erase the model/source receipt’s residuals.

## Commands and verification

Commands ran from the owned directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_joint_trace
PYTHONDONTWRITEBYTECODE=1 python3 fixtures.py --out results_small
PYTHONDONTWRITEBYTECODE=1 python3 fixtures.py --out results_source_geometry --source-geometry
PYTHONDONTWRITEBYTECODE=1 python3 joint_trace.py results_small/traces/mixed_prefixes_m4.json --policy finite_w2_c1 --output evidence/cli_replay.json
PYTHONDONTWRITEBYTECODE=1 ../.sco140-venv/bin/python n4_adapter.py
```

Exact outputs and timestamps are saved in `evidence/verification.json`, `test_output.txt` and `n4_bridge_verification.json`. Scalar output: `Ran 20 tests ... OK`; each geometry emits 96 main and 16 routing-mode scenarios. N4 output: `cases: 76`, `state_mismatches: 0`, `target_acceptance_measured: false`. CPU runtime: Python 3.9.6, PyTorch 2.8.0, deterministic algorithms, one intra/inter-op thread. A post-run check confirms M=1 equals its policy-matched serial baseline and source hash matches the executing bridge receipt. `git diff --cached --check` passed for both implementation commits.

This delivery shows HOST instrumentation and exact synthetic CPU scheduling, with SIM source-sized traffic. It does **not** show target acceptance, useful text, clean data, N64 fit, physical deadlines, calibrated timing or tokens/s. No EMU or PHYS experiment was performed.

Recovery verification reuses the successful run receipts rather than replaying completed experiments. `verify_delivery.py` checks the 305 saved file hashes, current source pins, all 76 N4 case totals and route-order constraints, and the saved negative controls. `evidence/recovery_verification.json` records the result and command. The full model execution was not repeated during packaging. Source-sized payload constants come from canonical `codesign/event_sim/multi_position_v1.py:33–39` at the hash in `source_manifest.json`; finite expert copies are implemented in `n4_adapter.py:72`, event accounting in `n4_adapter.py:134`, and paired transaction checks in `n4_adapter.py:222`.

## Manually loaded skills and scope

This recovery read `/Volumes/NVM/n64-research/skills/MANUAL_LOADING.md`, the corpus `AGENTS.md`, `README.md`, research map and evidence rules. The exact skill paths and SHA-256 values are in `evidence/manual_skills.json`. Loaded in full: `n64-corpus-navigation`, `n64-platform-overview`, `n64-reference-research` (manual-loading path and canonical project copy), `n64-reference`, `n64-corpus-retrieval`, `tensor64-codesign`, `tensor64-branch-workflow`, `tensor64-evidence`, `n64-rdram-floorplan-codesign`, and the canonical `codesign-provenance` and `physical-evidence` skills. Paperclip's workflow skill governed document delivery.

The assignment's current owned-directory and read-only canonical-source rules take precedence over legacy worktree, startup and queue instructions. Console/HIL (hardware-in-the-loop), SC64, ROM/emulator build, GPU/training, Falcon decoder and unrelated device skills were intentionally not applied: no such operation or new physical claim belongs to this task. No unreadable selected skill path was encountered. The full automatic skill rollout is not certified by this manual loading.

## Plain-language handoff for the Tensor64 wiki

N5 now measures speculative progress and expert reuse together. Its CPU fixtures show why accepting many proposed tokens alone, or reusing many expert banks alone, is insufficient: the total executed traffic must be divided by the outputs actually committed. Delaying route information can eliminate an apparent byte saving even when token and expert IDs stay the same. The adapter catches premature routes and incorrect finite-buffer execution.

Evidence pointers: this issue's `report`, `results_n4/tables.md` and `results_n4/results.json` for the N4 transaction policy; `results_source_geometry/route_modes.json` for the causal counterexample; `evidence/verification.json`, `evidence/n4_bridge_verification.json` and `evidence/recovery_verification.json` for verification. All are HOST/SIM, UNCLEAN. No trained-student acceptance or speed result exists. The next measurement needs the named Arch A checkpoint, public evaluation inputs and a compatible proposal generator; deployability also needs N4's excessive snapshot memory replaced and validated. This handoff is ready for the Wiki Maintainer; the wiki and research corpus were not modified because this assignment permits writes only in the N5 directory.
