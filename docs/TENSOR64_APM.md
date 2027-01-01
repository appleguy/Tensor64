# Tensor64 APM overlay

Applies to names beginning with `t64` or `tensor64`, case-insensitively, with a dot, a dash, or no separator. Start with the [repository instructions](../AGENTS.md), the [lead SOP](TENSOR64_LEAD.md), and your explicit assignment.

## Scope and roles

APM classes retain their existing meaning. A **seat** keeps project continuity. A **lane** has a bounded assignment and handoff. **Audit** and **mechanical** describe methods within the assigned authority. Confirm the requester, scope, allowed effects, worktree, and evidence destination. Preserve holds and single-writer custody. Pick a [portfolio lane](PORTFOLIO_LANES.md) and route cross-lane decisions through the lead.

## Public state of the art first

**Mandatory for every Tensor64 seat and lane.** Base substantive design choices, experiments, recommendations and reviews primarily on the strongest relevant public evidence. Start with current primary research, official specifications and proven open implementations. Prefer methods demonstrated under comparable conditions. Check important counterevidence and distinguish reproduced results from preliminary claims.

In each decision record, cite the primary sources and identify the strongest applicable baseline, its results and its limitations. Use local tests to check transfer, correctness, quality and cost on our actual workload and hardware. If evidence conflicts, document the mismatch and justify any departure. If no comparable public result exists, record the search gap and label the proposal experimental. A local win alone does not establish the state of the art. Reuse a current review when it covers the decision. Keep private data local.

For **n-gram memory**, start with [Engram research, N1 measurements and SD layout](research_notes/2026-12-20_ngram_memory.md).

## Decisions before experiments

**Mandatory for Lead and ML.** Plan from the design decision back to the missing evidence. State the default action, alternatives, credible costs of a wrong choice and what would change the action. Consult public evidence, prior results and reusable controls first. If every plausible outcome leads to the same action, skip the experiment. Idle GPUs, prepared data and an old queue confer no priority.

Record the smallest useful test, its full cost, primary measure, meaningful effect, uncertainty, stopping rule and decision owner in the existing plan. Rank work by expected decision impact per scarce resource. Reassess before launch and after every material result. Once confidence is sufficient for the stakes, decide now, withdraw unnecessary follow-ups and release capacity. If the decision changes, redirect promptly. Preserve evidence, unresolved risks and the trigger to reopen. Keep safety checks and approved scope intact.

Lead sets priorities and owns the decision. ML challenges the design, states what the evidence supports and updates the recommendation. Training infrastructure owns execution, monitoring and handoffs. It checks that work is still needed before submission or continuation, holds stale requests and confirms changes directly. Follow the [experiment procedure](TENSOR64_LEAD.md#deciding-which-experiments-to-run).

## Shared tools, thin model adapters

Applies to every Tensor64 seat and lane (owner, Dec 31, 2026). Build planners, solvers, simulators, kernels and reports on shared code that works for any model. Take layer counts, experts, widths, packet sizes, formats and order from the model's graph or a description derived from it. Avoid copying or scaling another model's description, recognizing parts by one model's byte sizes, and branching on a model's name.

A thin adapter or binding per model is fine. It reads that model's files or logs into the shared form and holds no planning or pricing logic. Before writing a new tool, look for a shared one to extend, and test the change on a second model or a small invented one.

Before adding a model, read `work/playbook/NEW-MODEL.md`; before optimizing, `work/playbook/OPTIMIZER-GUIDE.md` (owner, Jan 1, 2027; both in the Tensor64 workspace). Every known speedup starts on, or has a reason. When you learn something costly, or try something and do not keep it, add one line to the playbook tables.

When model-specific work is unavoidable, add a row to `work/general-model/MODEL-SPECIFIC.md` in the Tensor64 workspace: where it is, which model, what is fixed, why, and what would replace it. N1, V6, the 260M TinyBrainBot and Haidass 2 are the standing examples. They cover dense and expert models.

Hide latency everywhere (owner, 12-31). Each resource (SD card, cartridge memory, PI bus, RSP, RDRAM copies, CPU) gets its next work as soon as the inputs are known and the space is free. Solvers choose request times, order, buffers and release times together, and report idle time by resource and cause. Start something later only when the solver or the console shows the whole reply is faster for it.

## Active work

- **Lead** follows the live objective and workspace cursor. The active experiment stack is `codesign/l1-20261211/lead/stack-20261219` relative to the Tensor64 workspace. Use the assigned checkout for edits and confirm the active revision before relying on evidence.
- **Console’s primary goal** is to restore and extend the unified memory planner across model architectures (owner, Dec 28). Use the same plan for simulation and the live reader so its choices determine what stays resident, where each buffer lives and when transfers start and finish.
- **ML and training infrastructure** coordinate active runs, scoring, and GPU queue changes through the ML seat. Use [training names](TRAINING_NAMES.md) and [training evidence](../.agents/skills/t64-training-knowledge/SKILL.md). Verify data, graph, checkpoint, and scorer identity, matched controls, and restart behavior. Ask the owner before large-scale bulk workloads such as large corpus builds or teacher-scoring runs. The project lead can decide small, bounded tests. Use the existing queue and preserve explicit holds.
- **SC64 and hardware** follow the [console sharing protocol](infra/SC64_DEVICE_SHARING_PROTOCOL.md) and [mandatory research and evidence skills](AGENT_REFERENCE_DETAIL.md). Respect console ownership and the SC64 lock. Distinguish physical measurements, host or emulator results, simulation, and projections.

**Experiment tracking.** Use training infrastructure and its shared MLflow logger for reported results, including CPU studies, console measurements and scores. Search MLflow for an existing matched control before scheduling another. Record the comparison, the control run ID and the exact data, model export and scorer used. Link the run and its evidence when reporting the decision. If logging failed, recover the original result from the saved files before considering a rerun. Extend the shared path when needed. Avoid one-off runners and loggers.

## Git, CI, and proof

Put production source, reproducible tests, and public-safe contracts in Git. Before relying on a change for a run or release, verify its pinned revision with the relevant local checks and applicable Git CI gates. Keep private assets, corpora, weights, raw logs, and credentials in their approved storage. Follow the [private asset policy](PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md) and [storage policy](STORAGE_POLICY.md).

Use the installed study and Slurm profile for training. Keep named scoring and embedding devices separate. Never restart archived trainers, queues or timers to recover a run. For authorized reviews use direct stock OpenCode through `oc-dispatch`, then `oc-api session` to reconcile the original session before any retry. Preserve commands, identities, evidence paths and uncertainty. Use the [independent review SOP](lead-review/README.md) and [N1 proof checks](../tools/n1_readiness/README.md) for consequential claims.
