# R2 blind grading instructions (off-panel grader)

You grade 3-4 anonymous research reports (R1.md, R2.md, ...) that answer the same frozen brief (brief.md) in your topic folder.
They come from different research engines; you do not know which, and you must not try to find out. Read ONLY the files in your
topic folder plus the web. Do not open anything else on disk (no repo, no other topic folders, no files outside your folder).

## Procedure
1. Read brief.md. List its numbered questions / deliverables exactly as the brief states them (Q ids as in the brief).
2. Read every report fully.
3. Fact-check: per report, pick the 5 claims its recommendations depend on most (a paper's existence + authors + year, a reported
   number, a dataset/harness capability, a licence). Verify each against a primary source (paper abstract/PDF, official repo or
   dataset card) with WebSearch/WebFetch. Record verdict: HELD / WRONG (what is right) / UNVERIFIABLE (what you tried).
   Use the same rigor for every report.
4. Score every report on every question, 1-5 each, on four axes:
   - correct: claims are true and sourced; numbers and attributions match primary sources (fact-check results weigh heavily);
   - depth: goes beyond the obvious; finds the relevant prior work; quantifies;
   - fit: respects the brief's constraints (hardware limits, English-only data, budgets, what the brief says is fixed);
   - action: gives a decision or a concrete next step the project can run, with a reason and a check.
   A question a report skips gets 1 on all axes with note "missing".
5. Rank the reports overall (ties allowed) with one sentence each on why.

## Output (write into your topic folder; then reply with only the summary)
- `grades.jsonl`: one JSON object per report x question:
  {"report": "R1", "q": "<Q id>", "correct": n, "depth": n, "fit": n, "action": n, "note": "<= 30 words"}
- `factcheck.jsonl`: one object per checked claim: {"report", "claim", "verdict", "source_url", "note"}
- `summary.md`: ranking, per-report strengths and weaknesses (<= 80 words each), total fact-check tally per report, the single best
  answer per question (report id), and any sign that a report was cut off or did not finish.
- Reply: the ranking line, the fact-check tally per report and the best report per question, <= 150 words.
