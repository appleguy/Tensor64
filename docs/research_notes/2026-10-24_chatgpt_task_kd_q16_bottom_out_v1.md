class: writeup
decision: The final runnable Q16 KD pre-registration t64-codesign hands to t64-training and wrx-lead (arms, seeds, caps, stop rules, scorer, heldout disjointness); applied once the Qwen-derived 16K tokenizer export exists.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64

# Continue and bottom out the Q16 KD pre-registration (continuation of zd 20261024-033212-575b; read-only on repositories, full-length drafts under the task directory)

The earlier thread ended STATUS: CONTINUE (owner 2026-10-24: "Some of the ones on distillation ... might not be bottomed out yet"). Read its results first: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-033212-575b/ (turn-3.audit.md, q16_bpb_candidate_1024.json, q16_select_validation_docs.py, q16_fixture_reference.py, test_q16_fixture_reference.py) and the overnight synthesis context in docs/research_notes/chatgpt_night_20261024/.

Do all of:
1. Find the actual Q16 train export (Private teacher_landscape_20261023 and the G1 views under /Volumes/NVM/Tensor64-Private) and verify the 1,024-document heldout is disjoint from it; if the export does not exist yet, state exactly which build step produces it and write the disjointness check as a script that runs the moment it exists.
2. Freeze the BOS/reset policy; write and test the exact-once per-document scorer for the 908 documents over 256 tokens.
3. Produce the final runnable packet: arm list, seeds, one-card caps, stop rules, pass/fail thresholds, and each remaining unknown with the single measurement that resolves it.
4. Say which arms you drop if cost halves, and which result would make you change the tokenizer choice.
Every claim cites file:line or a URL with the date read. Mark HOST, ANALYTIC, SIM-TICK and PHYSICAL separately. End with STATUS: DONE or STATUS: BLOCKED plus the exact blocker.
Never touch: repositories (drafts in the task directory only), GPU jobs, WRX80, the console, other agents, Git history.
