# R2 blind grades v1 (2026-10-20 08:1x PDT, t64-codesign)

Owner selector 23:0x 10-19 "Both, then compare" ("... gives the Luna-vs-Sonnet comparison you asked for at 8:1x PM; I grade them
blind"). Graders: four off-panel Claude Opus 5.5 subagents, one per topic, launched 07:4x; each saw only its topic pack (brief +
shuffled reports `R1..R4`, engine names redacted, `make_blind_packs.py` in Tensor64-Private/working/research_r2) and the web.
Rubric `grades/GRADER.md`: 1-5 on correct / depth / fit / action per brief question, plus 5-7 primary-source fact-checks per
report. The owner's manual GPT-6 Sol DR and Gemini Argon DR web reports were included blind (Gemini has no engram report).
Raw: `grades/<topic>_{grades,factcheck}.jsonl`, `grades/<topic>_summary_blind.md`, key `grades/labels_unblinded.json`.

## Result (sum of the four axis means, max 20; fact-checks HELD / WRONG / UNVERIFIABLE, all checks)

| Topic | Claude Sonnet DR | Codex Luna xhigh | GPT-6 Sol DR (manual) | Gemini Argon DR (manual) |
|---|---|---|---|---|
| KD | **19.2** (1st) 6/0/0 | 16.0 (2nd) 6/1/0 | 14.7 (3rd) 6/0/0 | 11.0 (4th) 3/6/0 |
| Eval / benchmark | **19.2** (1st) 11/0/0 | 15.4 (3rd) 8/2/0 | 16.6 (2nd) 9/0/0 | 14.0 (4th) 5/7/1 |
| Engram + tokenizer | **19.8** (1st) 4/1/0 | 16.0 (2nd) 5/0/0 | 14.8 (3rd) 5/0/0 | - |
| Teacher transfer | **19.2** (1st) 6/1/0 | 15.8 (3rd) 6/0/1 | 16.2 (2nd) 6/1/0 | 13.0 (4th) 5/2/0 |
| Fact-checks, all topics | 27/2/0 | 25/3/1 | 26/1/0 | 13/15/1 |

Per axis: Sonnet DR wins on depth (5.0 in every topic) and action; Luna's correctness is mixed (above Sonnet in KD 4.67 vs 4.5 and teacher 4.6 vs 4.2,
below in eval 4.0 vs 4.8 and engram 4.25 vs 4.75) and it is shallower (depth 3.0-3.5); Sol is accurate (1 wrong in 27) and moderately deep, penalized on fit
(its web brief had no repo access); Gemini is the least correct (more WRONG than HELD in KD and eval: misattributed papers, wrong
licences, a fabricated retention figure).

## Caveats (read before acting on the ranking)
- **Grader family:** the graders are Claude Opus; a Claude-family preference for the Sonnet reports cannot be ruled out. The
  fact-check counts are less exposed to that bias than the 1-5 scores, and they put Sonnet, Sol and Luna close (2, 1, 3 wrong)
  with Gemini far behind.
- **Not the same inputs:** the Sonnet and Luna runs had the repo and local tools (several Sonnet wins rest on measurements it ran
  itself: 10-seed Pythia-70M noise calibration, 12K/16K tokenizer sweeps); the manual web runs had the web brief only, so their
  fit/depth scores are not comparable to the agent runs.
- **Seat details:** "Claude Sonnet DR" = Sonnet high headless with the DR skill, stopped at 23:23 by a 429 usage limit, resumed
  at **low** effort without /goal (owner 00:0x); cost $48.75 list (sunk $31.10 + resumes $17.65). Luna = Codex gpt-6-luna xhigh,
  research profile, /goal; subscription, token use not recorded. All four Sonnet reports note the interrupted first pass
  (the 429); none of the 15 reports was graded as cut off.
- **Telltales:** the Gemini exports are ~2x longer with `[span_N]` export markers, so their blinding was weak.
- n = 4 topics, one run per engine per topic: enough to rank on this task class, not to route on (T7 rule: 3+ shared prompts per pair
  before routing; this round gives 4 for Sonnet-Luna, 4 for Sonnet-Sol, 3 for Gemini pairs).

## What this means for routing (input to the owner's Luna-vs-Sonnet question, OWNER ASKS 20:1x 10-19)
For open-book deep research with repo access, Sonnet (high, DR skill) produced deeper and more actionable reports than Luna xhigh
at similar accuracy, at a real Claude cost; Luna's are accurate but shallower. The owner's coding comparison (Sonnet medium vs Luna
xhigh) is a different task class and is not answered by this round.
