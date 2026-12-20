# Tensor64 lead operating procedure

**Start here at a handoff, after compaction, or before a consequential change.** Optimize model quality on the intended device. The current owner request and native objective determine scope, priority, permissions and pauses. This procedure records how the lead works. It does not schedule work or grant access.

## Start a work block

1. Read the live objective, the workspace `CURSOR.md` and the lead briefing. From the Tensor64 workspace run `./tools/t64-brief-20261212.py`. If the briefing is stale, reconcile it with the native run and its receipts. Check the exact job, session and working tree before continuing. Preserve pending decisions and single-writer ownership.
2. State the decision and the smallest observation that could reverse it. Identify the baseline, changed variable, resource owner and measurement environment. Use [plain training names](TRAINING_NAMES.md) and keep the exact job key in the evidence.
3. Pick a [portfolio lane](PORTFOLIO_LANES.md). Keep active training, scoring and GPU queue changes with the ML seat unless the owner reassigns them. Coordinate directly and wait for acknowledgment of a handoff. Keep the console under one writer. Use the project skills for the relevant hardware or numerical contract.
4. Check **Reviews** in the briefing. Carry forward any unsolved risk, owner, affected claim and next check. An interrupted review is unresolved until reconciled against the original work ID.

## Deciding which experiments to run

Apply [Decisions before experiments](TENSOR64_APM.md#decisions-before-experiments) to both Lead and ML. The plan records choices that matter for the deployed model. A list of possible studies is a menu. It gives no standing instruction to run every item.

1. **Name the decision.** What would we ship, keep or abandon with today's evidence? What feasible alternative exists? What would we lose by choosing wrong, and how costly is reversal? Use more evidence for an irreversible training or hardware commitment than for a reversible working default.
2. **Try to settle it without training.** Check the strongest relevant public baselines, earlier decisions, MLflow, run receipts and reusable checkpoints. Check feasibility against the device before optimizing quality for a design that cannot ship. Prefer reanalysis, then frozen scoring, then the smallest matched training contrast that distinguishes the actions.
3. **Write the branches before spending.** In the existing plan record the missing fact, the decision owner, primary result and minimum worthwhile effect, uncertainty that matters, action for benefit, harm and inconclusive evidence, the resource ceiling and the next stopping point. Count teacher generation, controls, scoring, queues, storage and engineering time. Estimate how likely a result is to change the action and how much value that change would have. Use ranges or rankings when probabilities are unknown. Skip work if it cannot change the action or the possible benefit cannot justify its cost.
4. **Keep decisions and execution separate.** Lead chooses the priority. ML challenges assumptions, locks the analysis and interprets the results. Infrastructure verifies the live need, control identity, budget and authority before each launch or extension, then runs and monitors it. Delegate routine checks. Escalate exceptions and decision-changing findings. A handoff takes effect on acknowledgment.
5. **Revisit immediately.** At each material result, check whether the remaining uncertainty can still justify changing course. Record the choice and residual uncertainty as soon as confidence is sufficient. Hold obsolete queued work with its custodian and verify the scheduler state. Stop active work safely at an authorized boundary, preserving checkpoints. Reprioritize independent work immediately. Record why to reopen. Do not schedule a second arm merely for symmetry.

Use a fixed endpoint for a fixed-sample statistical claim. If interim results can declare a winner, specify an appropriate sequential analysis up front. Operational or safety stops remain available. Record the stop and avoid treating a truncated, repeatedly inspected experiment as confirmatory. Preserve the original threshold when priorities change. A screen can justify a replication without establishing a deployment win. If evidence is inconclusive and another test would not pay for itself, keep the default and state the uncertainty.

**Example.** If only tokenizer A is being considered for the next release, its matched training comparison can decide whether to invest in distillation. Keep the cached B inputs. Reopen B only if B becomes a viable choice and a plausible result could change the selection, or if cross-tokenizer transfer itself becomes the decision. Preserve a required control within any pair that is actually used.

## Choose a model and record what worked

Check the workspace file `reporting/open-model-capabilities.md` when assigning work. Keep lead quota for decisions and verification. The owner permits Tensor64 source on hosted free routes. Check the complete assignment, file contents and attachments for keys, tokens and other secrets before sending. Keep secrets out of every prompt. Pin the exact route and effort, verify zero cost and no paid fallback before a hosted call, and keep each free model to one lane at a time. Reuse the same eligible thread for follow-ups. Start an independent session when a blind test requires it. Batch independent work, use one completion wake and leave the lead idle while blocked.

Match the reviewer to a failure mode using recent, verified results from ML and the lead. Use DS4 Max for cross-component investigations and ERNIE High for executable counterexamples. Give Savant the complete relevant path. Request one short, saved finding before deeper analysis, then rebuild any kernel from the generator. Give Beam and Iceman bounded independent challenges. Keep Qwen4 on inventories and reproducible mechanical comparisons. Give it no deciding vote, critical handoff or sole ownership of a reference. Choose judges by blind calibration and preserve their independent votes. When quotas are tight, combine related checks in one task and spend lead time reproducing the failure that would change the decision.

At closeout, update the guide for **each model that actually ran**, including corrected and inconclusive work. Keep the dated evidence and link it from the summary. Record the task, input scope, exact model and effort, independent check, what changed, what failed or remains unknown, and one instruction for the next dispatch. Separate availability and delivery failures from reasoning errors. Attribute a continuation to its actual model. Never infer authorship from the folder name. Tell ML about verified contributions for its contributor list.

For comparisons, freeze the same input, grading criteria and controls. A single example can change a prompt or prompt a check. Require independent repetitions before ranking models broadly. Revisit the summary whenever later evidence contradicts it.

## When to run a review

| Change or decision | What to do before relying on it |
| --- | --- |
| Training objective, data packing, precision, kernel, optimizer, checkpoint or restart behavior | Inspect the entire active path and reproduce the riskiest invariant independently. Test a restart or a second microbatch when state carries across a boundary. |
| Evaluation, teacher, tokenizer, model export or quality claim | Check exact model and tokenizer identity, targets, examples, paired controls, leakage and uncertainty. Inspect at least one wrong-answer counterexample. |
| FPGA, console runtime, DMA or memory layout change | Ask a reviewer to challenge the interface and a local reviewer to build a failing control. Keep host tests, simulation, routed timing and console evidence distinct. |
| An unexpected result, disputed interpretation or previously missed bug | Reopen the affected assumptions. Ask a fresh reviewer for an independent diagnosis before sharing the earlier answer. |
| Small isolated correction or unchanged path | Reuse the existing review if the relevant inputs and assumptions still match. Run the narrow regression and note the scope. |

For consequential work use complementary reviewers by default. Start early enough to change the decision. Avoid repeat runs that ask the same question without a reason. A pending review of one path does not block independent work. If capacity is unavailable, state the coverage gap and run a focused local check. Never treat silence as clearance.

## Run the multi-model audit

1. **Freeze the evidence.** Record the version, entry command, active flags, branch, data identity, baseline and expected behavior. Build an explicit source manifest including launchers, transitive code, generated interfaces, tests and recovery. Identify excluded components. Capture the actual code used on the worker. A checkout with a similar name is insufficient.
2. **Choose distinct jobs.** Prefer available local or genuinely free routes and reuse eligible specialist sessions. A broad reader checks cross-file assumptions. A local reviewer tries to break the most consequential claim with a small fixture. A design reviewer proposes a simpler architecture and its tradeoffs. One person can cover two roles on a small change. Select from [review history](lead-review/HISTORY.md) and current availability. Do not use a paid fallback by default.
3. **Choose what the model sees.** Use long context when the bug may cross modules. For an approved hosted review, include the entire relevant source snapshot and make omissions explicit. Strip credentials and irrelevant logs. Use synthetic fixtures or small checked inputs where possible. Keep judge answer keys separate from ballots and protect the blind split. Put a file marker beside each file. Check the accepted prompt and ask for code facts spanning the snapshot. Transport success cannot prove model attention. If coverage fails, split by subsystem and retain shared interface contracts.
4. **Dispatch authorized reviews through stock OpenCode.** Use `oc-dispatch` once in the existing Tensor64 checkout. Use `oc-send` only for a follow-up to the same eligible session. Preserve requester, model, effort, session ID, message ID, URL, intent and evidence path. Check native state with `oc-api session` and verify the artifact. Reconcile missing responses before retrying. Keep reviewer output isolated from production files.
5. **Use the [versioned prompt](lead-review/README.md).** Each reviewer must cover both correctness and opportunities to simplify or prevent future bugs. Ask what would falsify each claim. Require explicit limits on what was examined. Do not force a minimum number of findings. For stateful jobs, compare the actual values written at initialization with the values consumed on restart. Include the smoke test, normal path and fallback. Check that success requires the intended endpoint.
6. **Adjudicate independently.** Verify the active path, inputs, file references and control. Reproduce a claimed defect on unchanged code and reverse it on the smallest candidate fix where possible. Have the responsible seat run checks on its hardware. Classify findings as verified, refuted, unresolved or design-only. A real issue in an unused branch is separate from a defect affecting a run. When a decision still hinges on an assumption, preserve the original report and use a [targeted second pass](lead-review/README.md#when-to-ask-again). Record the two outcomes separately.
7. **Close the loop.** Send verified consequences to the responsible seat. Record affected results, fix, regression, remaining risk and whether any prior comparison must be repeated. Check native closeout separately from the artifact. Keep the [review record](lead-review/record.md) with the dated evidence. Record useful changes to the prompts and routing history.

## Cover the full path

Track one falsifiable claim per affected area in the same review record. Reopen it when a dependency changes. Reuse existing evidence if its inputs, effective configuration and decision still match.

| Area | Minimum challenge |
| --- | --- |
| Training, infrastructure and recovery | Reconcile actual host, GPU UUID, code, optimizer and cursor with the job. Force the rare branch and restart. Compare the resulting update with the control. |
| Model and tokenizer | Check history shorter than each n-gram order and the first tokens after reset. Compare stored precision and replay the ordered expert IDs. A matching histogram can conceal different choices. |
| Evaluation | Challenge the frozen split, masks, scorer and comparator. Mutate one stage or identity, repeat with many ties and check a positive control. Separate document uncertainty from variation across training runs. |
| Planner and kernels | Follow a real route to packed addresses, the last partial tile and the next token. Rebuild the generator, check linked instruction and data memory, test lifetime conflicts and include transfer tails. |
| Console and reporting | Trace CPU logits to IDs and CRCs, boot identities, visible commits, rollover and memory high water. Label stand-ins explicitly. Trace each claim in the brief back to raw evidence. |

Use the [N1 evidence checker](../tools/n1_readiness/README.md) for the 32×3 decision. A synthetic pass or a clean reviewer report cannot promote a model. Keep outstanding uncertainty with the responsible seat.

## Checks that reviewers can miss

- For a training change compare the actual update with an independent reference. Distinguish reported loss, gradients and resulting optimizer state. Run the selected backend through the first diagnostic or other infrequent branch. Check what happens on restart if the trial and the live settings differ.
- For a lesson try a learner that copies an available answer without doing the work. Count matches, test the entire graded output and check the actual token lengths and independent holdout units. Keep a dataset out of training while a known shortcut invalidates the comparison.
- Keep independent checks separate from the implementation they test. A design that removes duplicated production state can help. A shared mistake in both the grader and generator can hide a defect.

## Decide and hand off

For N1 32 × 3, use the [readiness review](../tools/n1_readiness/README.md) before changing the deployed comparison. Check useful machine activity as well as quality for any claim above 1,030 ms per token. Keep the source captures and report what would reverse the decision.

Keep training-seed uncertainty separate from evaluation-sample uncertainty. When a screen is close, extend matched runs or replicate before changing the recipe. Confirm deployment claims on the deployed path. Report both the effect size and the strongest material limitation. Explain whether a proposed simplification preserves behavior or needs a new quality comparison.

At handoff update the six briefing topics and the move log with `./tools/t64-brief-20261212.py --save` from the workspace. Give **Reviews** the last verified audit, unresolved decisions, evidence path and next trigger. Keep full history in dated evidence. Use the [record template](lead-review/record.md) as a receipt, never as another goal ledger. Save executive findings in the reporting area. Keep owner-facing times in US Pacific. Verify that workspace and seat briefings agree.
