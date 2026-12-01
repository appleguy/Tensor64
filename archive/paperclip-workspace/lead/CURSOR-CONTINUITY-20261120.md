# Tensor64 lead — durable continuity cursor

Written 2026-11-21T05:09Z (2026-11-20 21:09 PST) by the Gas City `tensor64-lead` session after
reading `PRIOR-LEAD-CONTEXT-20261120.md`, the Nov 19 tail of `lanes/tensor64-lead/CURSOR.md`, and
`HANDOFF-GAS-CITY.md`, and after one read-only live check of Flux. Historical plans are labelled
as plans; only section 1 is measured this wake.

## 1. Current state (verified read-only this wake, not from memory)

**Fresh run2 is COMPLETE, not paused.**
- `~/t64/fresh/run2/train_owner_resume.log` final line: `[+] Training complete: 3,014,656,000 tokens. Outputs in /home/tech/t64/fresh/run2`
- Last step 23000; `final.pt` 3,732,615,833 B at Nov 20 19:14; `latest.pt` 11,172,699,501 B
  (optimizer/engram-injected state); `ckpt_step_{20000,21000,22000}.pt` retained (`--keep-ckpts 3`).
- Step-23000 panel of signals: `loss 2.3625`, `val_nll_fineweb 2.874`, `val_nll_tinystories 1.5832`,
  `val_nll_instruct 2.9233`, `val_nll_facts 2.3359`, `val_nll_factmc 2.6715`, `qat true`,
  `qat_q15_clamped_tiles 0`, `nonfinite_total 0`, `tok_s 42434`, `gpu_peak_gb 21.53`,
  `moe_dead_expert_frac` 0.0 for every group.
- Launch config actually used (`~/t64/fresh/run_run2c.sh`, commit-pinned `411db8f25`):
  `--batch-size 8 --seq-len 1024 --grad-accum 16` = 131,072 tokens/step; 131,072 × 23,000 =
  3,014,656,000 (exact match with the log and with `tokens_seen`).
- Document masking is ON: `[*] attention mask: doc_mask=True (bos 0) window=0`.
  `window=0` means the late 128-token sliding-window stage was **not** applied.
- 1024-token capability was injected on resume, not from step 0: `train_c.log:12`
  `length extension on resume: old checkpoint without injected values; max_seq_len -> 1024`
  (step 2550); the owner-relocation resume at step 21849 logged `max_seq_len 1024 -> 1024`.
- Held-out **panels exist only for s6000 and s12000** (`panels_heldout/run2_s6000.*`, `run2_s12000.*`).
  There is **no s23000 / final-checkpoint panel**, so final coherence is unmeasured.
- Flux GPU state: GPU0 3090 **idle** (0 MiB, 4 %); GPU1 3070 runs `flux-qwen.service` (active,
  7,224 MiB) — a separate live workload, leave alone.
- Beads still unreachable this wake: `bd ready` → `dolt circuit breaker is open: server appears down`
  (plus a deprecation warning that `dolt_server_port` in `/Volumes/NVM/Beads/.beads/metadata.json`
  is no longer the primary source). No bead status can be read or claimed.

## 2. Historical intent and what of it actually ran

- Owner intent (Nov 19, recorded in `docs/research_notes/2026-11-20_coherence_plan_of_record.md`):
  plausible, clear, ideally on-topic D640 text with no general-quality regression; English-only,
  no code/math corpus; long-document training instead of 64-token windows.
- Planned ladder: 512 → 1024 → 2048, document masking, eventual 128-token sliding-window stage,
  late QAT. **Executed:** document masking (yes), 1024 max window (yes, injected at step 2550),
  2048 (no — steps were fixed at 23,000), 128 sliding window (no — `window=0`),
  QAT (yes, `--qat-start-frac 0.75`, re-enforced at resume step 21849). These were plans; only
  the config/log facts above prove execution.
- Old-lead blind-rating outcome (rater `oc-lanes-1110`, Nov 19 20:15Z; this is the earlier D640
  matched story/control pair, **not** run2): blinded true counts A/B/C continuity 25/20/22,
  causal 21/16/22, complete_ending 0/0/0, premature_eos 60/60/60, 77/180 off-task; unblinded
  coherence parent 6 / control 0 / story 36 (commit `1564b8608`). Reading: a story-retention gain
  but no ending or general-coherence win; retention gate kept the parent. Per the prior-context
  file: do not claim a quality win without held-out evidence.
- **Correction to my own earlier handoff** (`HANDOFF-GAS-CITY.md` §"Corpus and training plan of
  record"): "only 512 was executed in run2" is not supported by the launch arguments — run2c
  launches `--seq-len 1024 --batch-size 8`. Residual ambiguity: 16×512 and 8×1024 give the same
  131,072 tokens/step, so the logs cannot prove the per-step split; treat "the 512→1024 transition
  happened at/near step 2550" as likely, not proven, and do not claim a 2048 stage at all.

## 3. Open uncertainties and conflicts (do not settle unilaterally)

1. **Tokenizer of record.** `SPEC.md:28,30` states 16,384 IDs; run2 used `vocab_size 8192`
   (frozen `tokenizer.json`, MANIFEST 8K). Changes ROM size, Engram table and every eval binding.
2. **`final.pt` integrity.** Asserted from size/mtime only. No SHA against a manifest, no reload
   test. A strict weight-load check would be cheap and would also confirm the 1024 geometry.
3. **Final quality.** No final panel and no blind side-by-side at s23000; the owner's acceptance
   test is sample-based, so run2 currently has zero evidence of meeting it.
4. **Beads.** Unknown whether the outage is planned (Multica/Gas City migration) or accidental;
   consequently `t-train`, `t-demo` and `b-5fbif.*` status is unknown and unclaimable.
5. **Corpus slot naming.** The fresh-run manifest's "tinystories" slot is edu/web content and the
   textbook slot was Cosmopedia-only at build time (FineWeb-Edu filter was still running); the
   realized mix (`fineweb 0.59 / tinystories 0.25 / facts 0.08 / instruct 0.08`) is not
   token-for-token what the plan describes. Confirm from MANIFEST before quoting corpus claims.
6. **Old AO work.** `tensor64-10`'s worktree holds unpushed commits: preserve, never use as a
   working checkout, never reset/rebase/delete.
7. **Falcon quant lane.** mixB/w5s/w4s arms were SIGTERM'd; per-arm JSONs intact, no RESULT.md,
   no bead claimed. Paused workload, artifacts valid.

## 4. Next actions (ranked; every compute step needs coordination)

1. **Beads decision (operator/platform lead).** Restart the dolt server or confirm Beads is
   intentionally paused for this cycle. Nothing can be legitimately claimed until then.
2. **Read-only final-checkpoint evaluation** (cheapest real signal): run
   `sample_checkpoint_panel.py` on `final.pt` at s23000 — 20 story openings + 20 prose/web prompts,
   300 tokens — on FLUX CPU or the idle 3090, with explicit authorization. Compare against the
   s12000 panel and the parent. This is what the owner reads; do it before any new training.
3. **Integrity check on `final.pt`** (same authorized window): strict weight load / geometry check;
   record size, mtime, and whether the 1024 geometry loads. No hashing needed to start.
4. **Record run2 completion durably** (Beads comment on the training item, else this file): step,
   tokens, final NLLs, artifact paths, "finished, not stopped", and the config that produced it.
5. **Resolve the 8K/16K tokenizer question with the owner** before any export, ROM-size or N64
   acceptance claim.
6. **Only with fresh owner authorization:** plan the 2048 stage and/or 128-token sliding-window
   stage as a new run resumed from `final.pt`, plus a blind s23000-vs-parent rating.
7. **Falcon quant** arms b/w5s/w4s (CPU-only, ~43 min/arm, verbatim commands in that lane's
   `HANDOFF-20261120.md`) only if the owner prefers N64-side progress over D640 evidence.

## 5. Standing boundaries for this seat

- All project work and commands anchored at `/Volumes/NVM/AI_Coding_Projects/Tensor64` (single
  checkout, `main`, clean). Load root `AGENTS.md` and `.agents/skills/*` **by absolute path** —
  repo skill discovery is not automatic in this session (they are absent from
  `~/.config/opencode/skills`).
- No training, GPU job, console/SC64 operation, service change, new agent, or owner-wait bead claim
  without coordination from the platform lead/owner. `flux-qwen` is off-limits.
- Evidence labels stay separate (MEASURED-PHYS / MEASURED-HOST-GPU / SIM-TICK / ANALYTIC /
  REPORTED / HYPOTHESIS). Physical console remains the timing authority.
- No quality claims without held-out evidence; no export/N64 acceptance claim while 8K vs 16K is open.
- No Paperclip writes. Personal device identifiers stay out of anything shared.
- Every arithmetic/unit/time conversion via a tool, quoted — never in-head.

## 6. Restart reads (in order, bounded)

1. This file.
2. `Tensor64/docs/research_notes/2026-11-20_coherence_plan_of_record.md` (owner's definition of success).
3. `/Volumes/NVM/Tensor64-Private/working/fresh-run-20261119/MANIFEST.md` (corpus actually shipped).
4. `workspaces/tensor64/lead/HANDOFF-GAS-CITY.md` (session capabilities, Falcon state, ranked actions).
5. `workspaces/tensor64/lead/PRIOR-LEAD-CONTEXT-20261120.md` (what the old lead intended).
6. Live check when needed: `ssh tech@flux` tail of `~/t64/fresh/run2/train_owner_resume.log`.
   Do **not** reload `lanes/tensor64-lead/CURSOR.md` wholesale — Paperclip-era index, misleading
   without the Beads reads it assumes.

Next-difficulty: 2.0 (one bounded authorized read of `final.pt` plus a panel; no repo edits required).

## Pause pointer 2026-11-21T06:26Z

Seat paused on the lead stand-down order (Agent Mail 14115, 2026-11-21T00:13:43Z). Everything
above stands; nothing was stopped to reach this state. Read
`PAUSE-HANDOFF-20261121.md` **first** on resume: exact before-state, the four artifacts landed
this pass with hashes and the one command that reproduces them (`slm/parity_test.py` → 7/7),
the two owner-only blockers, and the resume point for each gate. `b-9jicq` keeps its claim and
its "PAUSED at a safe checkpoint" comment; `b-xk7f6` is parked with its records unchanged.
