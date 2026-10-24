class: writeup
decision: The factorised 16K head and input-path specification t64-codesign hands to t64-training (quality trial) and to Tick (new event kinds); t64-codesign applies the Tick part, t64-training the trial.
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64

# Continue and bottom out the factorised 16K head design (continuation of zd 20261024-041216-ce41; read-only on repositories, drafts under the task directory)

The earlier thread ended STATUS: CONTINUE (owner 2026-10-24: "Some of the ones on distillation ... might not be bottomed out yet"). Read its results first: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-041216-ce41/ (turn-3.input_path_comparison_draft.md, turn-3.static-checks.py and the earlier turns), plus codesign/event_sim/vocab_whatif.py and the head probe evidence (vocab_head_probe in Private working).

Do all of:
1. Write the exact Tick additions as a spec: event kinds, fields and dependencies for EMBED_PI_ROW_READ, EMBED_RSP_A_TRANSPOSE and HEAD_A->CPU_QUANT->HEAD_B; mark each constant calibrated by an existing probe versus UNKNOWN.
2. Write the trainer comparison config for 16K dense upper bound, tied rank128 and separate-input rank128: same tokenizer, same byte budget, seeds, pre-registered BPB pass/fail thresholds, one-card cost.
3. Choose between the two input ABIs, or give the single experiment that decides.
4. List what the physical probe still lacks for a hardware PASS, as a ROM outline.
Every claim cites file:line or a URL with the date read; HOST, ANALYTIC, SIM-TICK and PHYSICAL labelled separately. End with STATUS: DONE or STATUS: BLOCKED plus the exact blocker.
Never touch: repositories (drafts in the task directory only), GPU jobs, WRX80, the console, other agents, Git history.
