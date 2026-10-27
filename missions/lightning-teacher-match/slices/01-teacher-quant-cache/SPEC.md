---
id: OPR.99.0.1.1
slice: 01-teacher-quant-cache
mission: lightning-teacher-match
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Quantise the Lightning teacher on the 4090s (3090 later), measure fit, speed and fidelity against BF16 on the same held-out windows, and start collecting trainer logits with a replay-validated cache."
depends_on: []
---

# Slice 01 — Teacher quant and logit cache

## Intent

Quantise the Lightning teacher on the 4090s (3090 later), measure fit, speed and fidelity against BF16 on the same held-out windows, and start collecting trainer logits with a replay-validated cache.

## Mini-requirements

1. A quant of the Lightning teacher that runs on one 4090 (the 3090 only in a GLM-offline window the owner agrees), with fidelity against the BF16 teacher on the same 64-document Stage A panel and 1024-byte windows used for the Qwen receipts (bits per byte and per-window KL), plus tokens per second, memory and stability. HYPOTHESIS, not a gate: a quant of at most 19.5 GB loses at most 0.010 bits per byte; if not, test a two-card split or host-held experts and measure the speed cost. Owner direction once Lightning was selected: report a quality-versus-speed frontier and optimize throughput of the batched forward job; a slightly worse quant that is significantly faster is acceptable (working tolerance 0.030 bits per byte against BF16, 0.010 preferred; the owner can change it).
2. First measurements in plan order: fit and quant fidelity; full-projection, alignment and target fidelity; end-to-end economics. Every number carries a route label (PHYS, EMU, SIM, HOST, ANALYTIC).
3. A trainer-logits cache: writer plus replay validator passing on real Lightning rows, top-k (32 vs 64) chosen from retained mass measured on those rows, and a shard manifest with throughput.
4. Owner direction on running the 4090s (durable config in operator-agent row qitem-20261027180816-b9b88b7afd96b2e5): t64-training operates the two WRX 4090s directly and autonomously (no per-job admission); wrx-lead is the authority for reboots, power, driver, BIOS, hardware stop rules, the 3090 and GLM, and their stop wins. The slice spends no cloud money; bigger or rented hardware needs the owner's explicit go with a cap.

## Proof contract

- [ ] Result note with receipts, hashes, route labels and the GPU lease-file entry for each measurement; t64-reviewer verdict or listed findings. If the GPU access path is not working, instead operator-agent's or wrx-lead's reply naming the blocker, with an owner and a default.
- [ ] Replay-validator output on real Lightning rows, the retained-mass table behind the top-k choice, and cached logits reproducing the teacher's own NLL on sample windows.

## Question

Which quant of the 30B-A3B teacher fits, runs fast enough and stays faithful, and what does its logit cache cost to build and replay?

## Source

`docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md` (sections 1 to 7); package `experiments/teacher_transfer_v1/lightning30b_package`; wrx-lead's replies through t64-lead.

## Findings

Nothing measured in this scaffold yet. Results land in PROGRESS.md as they are captured; evidence goes under proof/

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
