# Running an independent review

Use the [lead procedure](../TENSOR64_LEAD.md). [CURRENT](CURRENT) selects the default prompt. The [history](HISTORY.md) links each version and explains why it changed. Keep previous versions intact. Use the same core questions across specialties and change the assignment around them.

## Prepare a review locally

Write a short `brief.md` using the checklist below. From the repository root, set `CASE` to a new dated review folder and `SNAP` to the directory containing the approved `src` tree and its `MANIFEST.sha256`. Each manifest line gives a SHA-256 and one path relative to `src`. Check the list and the assignment before using them.

```sh
python3 -B scripts/prepare_lead_review.py \
  --brief "$CASE/brief.md" --source "$SNAP/src" \
  --manifest "$SNAP/MANIFEST.sha256" --output "$CASE/review"
```

The command only prepares `TASK.md` and `request.json` in a new directory. It verifies every listed file and records the template, brief, task and source hashes. Default `local` mode gives the reviewer local paths. For an approved long-context assignment, `--mode inline` includes the listed text and file markers. For a design question, use `--mode design` and omit both source arguments. Use `--version reviewer-v1.md` to reproduce a historical prompt. Never send a local-path assignment to a hosted model.

Inspect the prepared assignment, then follow the managed handoff in the lead procedure. Compare what was actually accepted with `request.json`. Record coverage separately. A correct marker shows access to that location and says little about how thoroughly the model reviewed it.

## Choosing a first pass

Use [version 3](reviewer-v3.md) with `--version reviewer-v3.md` for a disputed measurement or a checker that can accept a plausible wrong result. It asks for an ordinary passing input, a specific counterexample, and evidence of decision impact. Keep [version 2](reviewer-v2.md) available for a matched comparison. Compare the same snapshot, model and effort in independent sessions. Record reachability, false alarms and missing coverage alongside verified findings. A different number of reported issues alone is inconclusive.

## When to ask again

Use a follow-up if a specific unresolved boundary could change the decision. Keep the first report and score it before sharing any clues. Reuse its exact session for a directed test. If you need independent discovery, use a fresh conversation with the same approved inputs and an answer key withheld from the reviewer. Avoid a new dispatch when a local test will settle the question.

For a completed inline review, write a short `second-brief.md` with the new work ID, permissions, question, output location and managed closeout. Use [followup-v1](followup-v1.md) to test a claim against the original input. A changed source snapshot needs a new first review or an explicitly scoped review of the changes.

```sh
python3 -B scripts/prepare_lead_review.py --mode followup \
  --brief "$CASE/second-brief.md" --prior "$CASE/review" \
  --result "$CASE/review/RESULT.md" --output "$CASE/second-review"
```

This prepares a short question locally. The receipt records the original request, task and report hashes. The prompt includes neither the original answer nor another copy of the code. It asks for literal ten-character file markers without including the expected values. Verify the original session, report and accepted prompt against native evidence before dispatch. The preparation tool cannot verify that relationship or restore lost context.

Compare the result with an actual execution when applicable. Record separate totals for unaided findings, findings after a hint, plausible claims refuted by tests and failures first discovered during execution. Score proposed simplifications by the invariant they preserve and the control that could disprove them.

## Compose the assignment

- Give the exact work ID, requester, allowed input, output folder, result file, boundaries and closeout instructions from the managed launcher.
- Include the versioned prompt verbatim. Record its SHA-256 and the final assignment SHA-256 separately.
- State the decision, active configuration, baseline, invariants, source hashes and what lies outside the snapshot. Select one lens from the table. Ask for source locations and a small falsifier. When the approved source is embedded, ask for markers and specific code facts from widely separated files.
- Let each reviewer reason independently. A follow-up can expose opposing evidence after the first answer. Keep reproducers, discarded ideas and negative results with the review.

| Lens | Question to append |
| --- | --- |
| Whole path | Trace one example or transaction from the actual entry point through every state change. Where could two correct-looking components disagree? What single owner for shared state would remove a risk? |
| Local reproduction | Exercise the failing edge and a control on a copy. Can you make the test fail for the right reason? What is the smallest behavior-preserving repair? |
| Recovery | Interrupt between two irreversible steps. Which state is authoritative? Can an accepted endpoint, acknowledgment or checkpoint be stale, partial or from another branch? |
| Experimental rigor | Which comparison would change the decision? Check pairing, denominators, information available to each arm, clipping, resets, duplicate samples and independent units. |
| Simplification | What code or mutable state could be deleted? Show a remaining risk, the compatibility cost, a reversible transition and an acceptance test. |
| Hardware | Which simulator assumption changes the result? Separate logical correctness, timing constraints and observed behavior at the device interface. |

## Improve the next prompt

The [interruption exercise](examples/README.md) includes a known failure, passing controls and a refusal. Keep its answer key private from reviewers. Use one [record](record.md) per decision in the dated project evidence. At closeout count independently verified findings and misses, false positives, design proposals tested and adopted, and incomplete reviews. Track infrastructure failures separately. A review that prevents an unnecessary rewrite can be productive.

If a reviewer missed an important invariant, accepted a broken control or produced an unusually useful test, save the smallest representative case. Run the old and proposed prompt against that case and a passing control when practical. Record the new version, reason, evidence and downside in [HISTORY.md](HISTORY.md). Change [CURRENT](CURRENT) only after the change has helped. Revert by restoring the previous filename. Run `python3 -B scripts/test_prepare_lead_review.py` after changing the prompt set. Keep the old prompt and its links so historical findings remain reproducible. Avoid adding one-off incident detail to every future review.
