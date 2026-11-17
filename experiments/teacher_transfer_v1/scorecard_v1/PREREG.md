# Chat quality scorecard v1: preregistration (b-913l.1)

Frozen before any judge output is read. Subject rows: shipped 81bf07a6 baseline first; later checkpoints use the same panels, judges and thresholds.

## Panels
- Single-turn: 20 prompts drawn (seed 913) from fixed95 minus the 21 pretrain-scan-flagged items (leakage audit t-train.18); key = the model-written neutral reference (NOT a verified key: factual correctness is therefore judged against the reference by both judges, and flagged "reference-keyed").
- Multi-turn: 10 authored conversations, 5-6 user turns each (`multiturn_panel10.jsonl`), including one memory probe turn per conversation (asks about an earlier turn), all within the 256-token window.
- Owner blind packet: 20 answers per round, assembled from the single-turn panel and multi-turn probe turns with the blind-bundle tool (key kept separate); a round is posted per checkpoint under test.

## Generation
Shipped sampler: repetition factor 1.3, deterministic greedy (g2a). Answer cap 64 tokens per turn. Trainer CPU forward stands in for the console (b-ecz: 2,048/2,048 parity); a console-identical integer re-run of the 20 single-turn prompts is the confirmation step and any divergence is reported.

## Dimensions (each scored separately, no composite)
1 coherence (0/1 readable, on-topic sentences); 2 factual correctness (0/1/2 vs reference); 3 relevance (0/1 answers the question asked); 4 persona/2002 frame (0/1 no post-2002 or anachronistic claims, honest identity); 5 length/format (0/1 ends within cap with a complete sentence); 6 EOS and loops (mechanical: stop=EOS/EOT and no repeated 4-gram >=3 times); memory (multi-turn probe turn correct, 0/1).

## Judges
Sabi (W680, reasoning model, max_tokens 3000) and DeepSeek (maya-ds4, WRX80, GPU2) each rate every answer blind with the same rubric, temperature 0. Cohen's kappa per dimension on the binarised ratings; a dimension with kappa < 0.60 is reported as "judges disagree" and its CI uses the stricter judge only as a sensitivity row. Mechanical dimensions (5, 6, memory exact-match) need no judge.

## Statistics
Unit = prompt (single) or conversation (multi). Paired comparison between checkpoints: prompt-level bootstrap (10,000 resamples) over matched prompts, one primary trajectory per prompt. 95% CIs. Seeds are training seeds when several exist; cluster by training seed first, then prompt.

## Thresholds (decided now)
- Baseline row is reported with CIs; no pass/fail.
- A checkpoint "improves" a dimension only if the paired CI lower bound > 0 and the point gain >= 10 percentage points (dimension 2: >= 0.2 mean rating points).
- Gate for calling a model chat-usable: coherence >= 50% [CI lower >= 35%], EOS/stop rate >= 80%, loop rate <= 20%, per the G2-B rubric style (>=10/20 coherent).
- Owner blind packet: informational; disagreement with judges on coherence > 25 pp triggers a rubric review before any further scoring.
