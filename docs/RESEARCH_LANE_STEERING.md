# Tensor64 research-lane steering

Owner direction (2026-11-14, Beads b-913l.7): steer Tensor64 research lanes so they learn as much as possible per pass. Tensor64 research may run past the fleet's Codex pace parking, but only under the efficiency oversight described here.

This file adds to the fleet research standard (`lanes/RESEARCH.md`). It does not replace it. Survey questions ("what already exists?") keep the fleet bar: saturation, sources and the two Web rounds. Decision questions ("which option do we build?") follow the rules below. The lead owns the stop decision; the checker only flags.

## Why

These are the failure modes we observed:

- **The numerics audit looped.** It ran 313 passes and kept searching after the lead called it saturated at pass 235. It was the largest single Codex consumer for 6 hours.
- **Lanes studied the wrong problem.** Research lanes studied second-order distillation and tokenizer questions while the receipt `g2b_sft_skipped.json` already showed that SFT never ran. That missing step was the first-order cause of the incoherent answers.
- **Pass counts and source counts were treated as progress.** What matters is whether a decision moved.

## Rules for every steered lane

1. **Question card first.** TASK.md opens with a `## Question card`:
   - the decision it moves (a Beads id);
   - the options;
   - the current belief and its confidence;
   - the finding that would flip it;
   - the cheapest action that could tell the options apart.

   Type is `survey` or `decision`.
2. **Ground truth before literature.** Pass 1 reads our own receipts, manifests, eval outputs and configs: what actually ran, on which data and checkpoint. Record any contradiction with the plan as a fact, because these are the cheapest high-value facts there are.
3. **Experiment over reading.** If a CPU or local experiment on our own artifacts could settle the question in about an hour, run it in the lane, and log the command and output path. GPU0 work goes to the training seat as a Beads item; the lane does not run it.
4. **Ledger every pass.** Append one row to `LEDGER.tsv` in the lane dir. Use tabs, with this header:
   `pass	utc	kind	new_facts	decision_delta	fact	source	next`
   - `kind` is one of `ground-truth`, `search`, `experiment`, `web` or `synthesis`.
   - `decision_delta` is one of these:
     - `none`;
     - `shift` (confidence moved);
     - `flip` (the preferred option changed);
     - `resolved` (the decision is made).
   - `fact` is the single most decision-relevant new fact, with numbers.
   - `source` is a URL or a repo path.
5. **Learning-rate stop (decision lanes).** Three consecutive `none` rows mean the lane is not learning. The next pass must do one of three things: switch to an experiment, fire its final Web round and write the synthesis, or write `Done:` with what is known and the remaining gap. A `resolved` row leads to synthesis and the integration trigger within one pass.
6. **Pass budget.** The lane's `PASS_BUDGET` file (not `BUDGET`, which the supervisor reads as a token budget) holds the number of passes before a re-brief. The default is 12 for decision lanes and 40 for survey lanes. At the budget the lane writes `Incomplete: budget reached` plus its best answer. The lead then re-briefs it (a new question card) or closes it.
7. **Integration.** As in the fleet standard: a Beads comment or `integrate` item on the decision's Beads id, plus a peer-mail section to the integrator.

## Oversight and the pace exemption

- **The checker.** `scripts/t64_research_check.py` runs from the one ztick scheduler every 30 minutes. For each lane with a `STEERED` marker it reads LEDGER.tsv, ATTEMPTS.tsv and RESULT.md, and writes a digest row to `/Volumes/NVM/AI_Agent_Runtime/state/t64-research/digest.tsv`.
- **Flags.** The checker raises these flags:
  - `no-ledger`: 2 or more passes without a row;
  - `dry`: 3 `none` rows in a row;
  - `budget`: passes are at or above BUDGET;
  - `resolved-open`: a resolved row, but RESULT is still Incomplete.

  It mails `tensor64-lead` once per lane and flag every 12 hours.
- **Automatic hold.** The checker writes `STOP` only in two cases:
  - passes reach 1.5 × BUDGET;
  - 5 `none` rows appear in a row.

  The lead removes STOP to continue.
- **Pace exemption.** A steered lane carries `PACE-EXEMPT`, and fleet pace parking skips it. The checker deletes `PACE-EXEMPT` when the lane trips `no-ledger`, because a lane without a ledger gets no exemption. The fleet's router-reported quota exhaustion still parks every lane.
- **Token checkpoint (supervisor, b-gfsk):** the supervisor also parks a research lane when it spends its token `BUDGET` (default 2M). Steered lanes set `FILER` to `tensor64-lead`, so the checkpoint comes to the lead, who either resumes with `supervisor research-goal deeper LANE_DIR TOKENS` or integrates.
- **Model choice.**
  - Luna medium: web search.
  - Local DeepSeek or Sabi: index digests and corpus reads.
  - Sonnet medium: experiments on our artifacts.
  - Web Extra High or Pro: synthesis and hard design.

  Never use Terra or higher for research.

## Creating a steered lane (native, no manual worktree leasing)

```sh
python3 scripts/t64_lane_init.py --name t64-<topic> --title "..." --bead <beads-id> \
  --kind decision|survey --option "..." --option "..." \
  --belief "..." --flip "..." --cheapest "..."
```

It writes the lane under `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/<name>/`: a `TASK.md`
question card, `PASS_BUDGET` (12 decision / 40 survey unless given), a `LEDGER.tsv` with the
required header, and `STEERED` last, so a half-written lane is never steered. It refuses a
non-empty lane without `--force` and never rewrites existing ledger rows. Route the carrying
Beads item to a pool (`gc sling <pool> "<bead>: <title>"`); the seat appends ledger rows in
the lane dir. Creating a new `STEERED` marker resets that lane's pass counters.

The checker sends its flags with `gc mail send --city /Volumes/NVM/GasCity tensor64-lead`
(the retired `peer-mail` binary is not used). `--no-mail` writes the digest without sending,
and only a delivered flag starts the 12 h dedupe window. Tests:
`tests/test_t64_research_check.py`, `tests/test_t64_lane_init.py`.

## Lead check-in (each wake)

- Read the digest rows, not the lane transcripts.
- Re-rank the open questions under b-913l by decision value × uncertainty ÷ cost. Fund the top ones and close the rest.
- When a lane flips a decision, update `por.md` and the plan in the same wake.
