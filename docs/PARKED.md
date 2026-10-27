# Parked work

Owner decision (rollout option B, item 3): these two efforts have no seat. Each keeps its artifacts, its last state, and the one trigger that revives it. Parked 2026-10-27. The active objective is in SPEC.md at the repository root.

## Neural Composer (music from a tiny fixed-point GRU on the N64)

**Last state.** Host fixed-point export meets its held-out tolerance. A composed full GRU step gives exact hidden states and Q12 logits in Ares using the 8x64 signed-INT8 RSP GEMV (four guest vectors, 740 GEMV tiles, zero mismatches). Six native audio ROM variants are built. Physical N64 timing, sustained audio and coexistence with the RSP queue are unmeasured, and there is no Neural Composer evidence from the physical console. NES-MDB rights clearance is not established.

**Artifacts.**
- Code and notes: `experiments/neural_composer/` (start with `README.md`, then `STATUS_AND_ROADMAP_2026-10-21.md`, `AUDIO_ACCEPTANCE_PROCEDURE.md`).
- Lane state, task and handoff files: `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/neural-composer/`.
- Corpus and derived scores are private under the Mac Pro research workspace, never in Git.

**Revive trigger.** The owner names Neural Composer as a goal again, or an independent stereo capture input exists and the console is free of `n64-runtime` fault work. The first step is the physical S0/RSP0 audio capture and underrun test in `AUDIO_ACCEPTANCE_PROCEDURE.md`, under the SC64 lock.

## N64brew mirror (complete local copy of the N64brew wiki and linked sources)

**Last state.** `mirror_n64_sites.py` in the separate local-only repository `/Volumes/NVM/n64-research` (never push, no remote; dated resume, robots and redirect checks, rate-limit deferral, integrity verification) captured 972 N64brew page and file-description URLs and 837 assets; all captured items pass integrity checks. Coverage is partial: five page errors, 15 rate-limited originals, 24 robots-blocked thumbnail redirects, 86 deferred asset URLs, and unverified all-page, all-file and history scope (`docs/N64_CORPUS_ACCESS_AND_RETRIEVAL_AUDIT_2026-10-08.md`). The last attempt was deferred at HTTP 429.

**Artifacts.**
- Tool, captures and the owner's exact requirement: `/Volumes/NVM/n64-research/` (`tools/mirror_n64_sites.py`, `GOALS.md`, `n64-reference/`, `provenance/`). Leave its existing dirty paths alone.
- Audit and background in this repository: `docs/N64_CORPUS_ACCESS_AND_RETRIEVAL_AUDIT_2026-10-08.md`, `docs/N64_SC64_ARCHIVAL_RESEARCH_REPORT_2026-10-04.md`.
- Resume notes: `/Volumes/NVM/AI_Agent_Runtime/state/z-agent/N64BREW-HUMAN-MIRROR-RESUME-20261019.md`.

**Revive trigger.** The owner asks for the complete wiki mirror (the requirement is recorded in `/Volumes/NVM/n64-research/GOALS.md`), or a training or research task needs N64brew text the current capture lacks. First step: read the saved robots and rate-limit state, run the verify-only pass, and record integrity failures separately from deferred and excluded coverage. No robots bypass, no rights inference, no upload without the standing rules.
