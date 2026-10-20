# W6 senior-review round (t64-codesign domain, round 1 of the T7 rolling panels)

Owner selectors 2026-10-19 20:3x-21:0x PDT (verbatim in the codesign cursor OWNER ASKS rows 20:3x / ~21:05 / ~21:08):
prompt "New W6 brief (Recommended)", shape "Core of W6 (Recommended)", models Argon ("Use Argon High"), GLM Full, Opus Max,
GLM Flash "Yes, non-blocking (Recommended)", grading "Blind + pre-registered (Recommended)", strategy "Decide after this round".
Method: z-agent `docs/research/model-comparisons/README.md` + `low-overhead-panels-20261019.md`.

- `prompt.txt`: the exact text every panelist gets (SYSTEM block = system prompt, USER block = user message). Frozen by the commit
  that adds it; sha256 in `SHA256SUMS`. Arm = evidence pack (core digest, ~3.1k tokens), no tools, for every panelist.
- Anchors: Q1 and Q2 are W4's Q1/Q2 verbatim, with W4's model/training facts and candidates C1-C5 unchanged (no newer quality
  results are given, so W4 and W6 anchor answers stay comparable). Hardware facts are updated to the 2026-10-20 evidence.
- Core: the owner's ~21:00 question (CPU alongside RSP; keep PI/RDRAM busy) + pre-registered predictions for probe plans P1-P6,
  which t64-codesign builds and runs on the console after all answers are in (W7).
- Deviation from the ~21:05 option text, decided by t64-codesign: the option listed "fused RSP elementwise ops" as a probe kind.
  SOL5 (2026-10-15/16, MEASURED-PHYS) already measured RSP softmax, RSP norm and full RSP activation fusion, all slower than the
  CPU in a serial schedule; those results are given as facts, and P3 tests the literal "CPU alongside RSP" split instead
  (CPU computes 1/32 of each GEMV). Reported to the owner.
- `lead_prior_t64codesign.md`: my own prior, frozen in the same commit, scored with the panel. Not shown to panelists. Any
  open-book arm must run without access to this directory.
- `answers/`: anonymized ids (A, B, C, ...); the id -> model key stays in `/Volumes/NVM/Tensor64-Private/working/w6_round/` until
  grading ends. `grades.jsonl`: one row per answer x question; grader not on the panel (or t64-codesign grading against evidence).
