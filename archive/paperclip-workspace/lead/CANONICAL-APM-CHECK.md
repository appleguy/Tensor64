# Prerequisite check: canonical checkout + APM guidance + repo skills (READ-ONLY)

Status: **PASS** — every required instruction and skill file is present and readable.
No training, GPU, bead claim, agent launch, service change or project-file edit was made;
this file is the only write.

## 1. Canonical checkout (the only one I will use)

| Fact | Value |
|---|---|
| Path | `/Volumes/NVM/AI_Coding_Projects/Tensor64` |
| Branch / HEAD | `main` / `01c3a6d18` "falcon quant recipes: mix design + text/stat extraction scripts" |
| Working tree | clean (`git status --porcelain` = 0 lines) |
| Worktrees / clones used | none; none will be created |
| Command anchor | every project shell command runs from this absolute path |

Repo `AGENTS.md` agrees: this Mac checkout is canonical, pushes target `main`, manual clones and
worktrees are forbidden, launcher-managed lane worktrees are the only exception (retired for this lane).

## 2. Guidance and skills I actually read in full

| Path | Lines |
|---|---|
| `/Volumes/NVM/Guidance/build/local/opencode/AGENTS.md` (build ID b48390bd0756) | 86 |
| `/Volumes/NVM/AI_Coding_Projects/Tensor64/AGENTS.md` | 70 |
| `.agents/skills/t64-ml-research/SKILL.md` | 23 |
| `.agents/skills/t64-training-knowledge/SKILL.md` | 40 |
| `.agents/skills/t64-training-knowledge/{results,recipes,n64_limits,sources}.md` | 55 / 66 / 36 / 30 |
| `.agents/skills/n64-reference-research/SKILL.md` | 47 |
| `.agents/skills/codesign-provenance/SKILL.md` | 32 |
| `.agents/skills/physical-evidence/SKILL.md` | 35 |
| `.agents/skills/n64-rdram-floorplan-codesign/SKILL.md` | 38 |
| `.agents/skills/runpod-community-pods/SKILL.md` | 61 |
| `.agents/skills/tensor64-assets/SKILL.md` | 37 |
| `/Volumes/NVM/n64-research/AGENTS.md` (corpus the hardware skills point at) | 43 |
| `SPEC.md` (product contract, §G2/G3 and tokenizer scope) | 93 |

Global owner guidance is applied as injected: `/Volumes/NVM/Guidance/owner-rules.md` plus the
protected owner-policy block reproduced verbatim at the top of the build AGENTS.md above.

Linked guidance verified present (not read in full, correct by design — read on demand):
`/Volumes/NVM/t64-ml-research/{README,GOALS,INDEX,RESEARCH_MAP,COVERAGE,UNANSWERED_QUESTIONS}.md` +
`SOURCES.json` (4.9 MB); `/Volumes/NVM/n64-research/{n64-reference/RESEARCH_MAP.md, n64-reference/INDEX.md,
n64-reference/SOURCES.json, skills/README.md, skills/ramp-up/README.md, skills/n64-corpus-navigation/SKILL.md}`;
repo `docs/{PORTFOLIO_LANES,AGENT_REFERENCE_DETAIL,CODESIGN_EXECUTION_CURSOR,PHYSICAL_N64_BENCHMARK_LADDER,
PRIVATE_ASSET_AND_LAN_IMPLEMENTATION,USER_REQUIREMENTS,REPOSITORY_WORKFLOW}.md`, `docs/N64_CORPUS_ACCESS_AND_RETRIEVAL_AUDIT_2026-10-08.md`,
`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`, `docs/research_notes/{ULTRA_DECISION_LEDGER,ASSUMPTIONS_REGISTER,
2026-11-14_model_quality_focus_plan,2026-10-13_principal_architect_cursor}.md`, `codesign/event_sim/README.md`,
`experiments/t64_quality/val_rescore_g2_v1.py`, `scripts/check_upstream_main_only.sh`. Nothing referenced is missing.

## 3. Skill discovery: confirmed NOT automatic (owner's warning is correct)

- The process starts in the fleet city workspace, so no project skill root applies.
- Only configured skill root is `/Users/tech/.config/opencode/skills` (46 entries: fleet `z-agent-*`, `n64-*`,
  `tensor64-*`). **Absent there:** `t64-ml-research`, `t64-training-knowledge`, `codesign-provenance`,
  `physical-evidence`, `n64-reference-research`, `tensor64-assets`, `runpod-community-pods`.
- No `opencode.json(c)` or `.opencode/` exists in the Tensor64 checkout.
- `~/.config/opencode/opencode.jsonc` `instructions` = the shell-guidance bootstrap only; repo `AGENTS.md` is not
  auto-injected. Consequence: I load repo guidance and skills by **absolute path**, as done above, every wake.
- That global config's `agent.qwen.permission` is now `{"*": "allow"}` (mtime 20:49) — matches the owner's
  authorization and explains why the native write test passed without a restart; no bypass was needed.

## 4. Guidance defects found (fixed nothing; project files are off-limits this wake)

1. `.agents/skills/tensor64-assets/SKILL.md:13` gives the canonical checkout as `/Volumes/NVM/AI Coding Projects/Tensor64`
   (spaces) — a literal follow fails. Correct path is `.../AI_Coding_Projects/Tensor64`.
2. Tokenizer of record is contradictory across sources: `SPEC.md:28,30` makes **16K** the choice with 8K only a G3
   memory fallback; `.agents/skills/t64-training-knowledge/n64_limits.md` says "Vocabulary 8K now; ~16K is about the
   plain-head ceiling"; the fresh D640 run used a frozen 8K. This needs one owner-level decision, not an assumption.
3. `codesign-provenance/SKILL.md` begins "Read `docs/CURRENT_PROGRAM_STATUS.md`", but that file self-describes as
   historical and defers to Beads `t-train`/`t-demo`; Beads is unreachable this cycle (dolt circuit breaker, port 49676).
   Working substitute: `docs/research_notes/` + `ULTRA_DECISION_LEDGER.md` (search by arm id) + `git log`.
4. `t64-training-knowledge` numbers are frozen at 2026-10-22 13:3x and it points at a 615 KB ledger; treat them as a
   baseline, append newer verdicts from the ledger/notes, never quote the 650M rows as long-horizon results.
5. `SPEC.md` cites Paperclip `SCO-*` decision cards; Paperclip is a frozen archive, so those are historical locators —
   Beads is the live ledger.

## 5. Operating constraints I will hold

- Project priority per `AGENTS.md`: model coherence/accuracy since 2026-11-14 (plan
  `docs/research_notes/2026-11-14_model_quality_focus_plan.md`, epic b-913l); Falcon is a calibrated workload only,
  paused unless the owner reactivates it. This is *narrower* than the D640/quant framing in the old cursor — the fleet
  cycle additionally limits Tensor64 to "preserve", so nothing runs until the injected lead context says otherwise.
- Evidence labels stay separate: MEASURED-PHYS / MEASURED-HOST-GPU / SIM-TICK / ANALYTIC / REPORTED / HYPOTHESIS;
  physical console is the timing authority, Ares and host runs are not.
- Concurrency gates: SC64 lock for console work, WRX80 queue admission + 20 GiB E: floor for training, no private
  payloads into git, `Tensor64-Private` for captures.
- Until prior-lead context is injected: no substantial project work, no training, no GPU, no bead claim, no new agents,
  no service changes.

Next-difficulty: 1.0 — prerequisites satisfied; the only open items are two owner-level facts (tokenizer of record,
Beads availability) that do not block orientation.
