# PREREG v1 (DRAFT) — D640 clean-story vs current-data continuation (CPU-only preflight)

Bead: `gc-7x4b` (canonical `t-train.48`). Written 2026-11-26 by sabi (xhigh trial `gc-xwg1`).
**Status: DRAFT preflight preregistration. Nothing is frozen, authorized or launched.** No GPU claim,
no GPU launch, no promotion. Only the Tensor64 lead can freeze this; the lead's 2026-11-26 07:04 PST
reroute ("use local models", luna→sabi) is noted and does not change this document's status.

## 0. Scope and non-goals

Compare, on a matched 1M-token continuation from the D640 lineage, a **clean-story arm** (short
complete human-authored works with verified endings and clear rights) against a **current-data arm**
(the existing recipe mix), and decide which data shape to carry into the next continuation.

- Preflight only: CPU-only feasibility, supply audit, token accounting, risk list. No training.
- GPU claim: none. Launch: none. Promotion: none.
- Does not touch the frozen P2 pool, the sealed fixed95/panel391 items, or any admission decision.

## 1. Question

Does continuing on a short, complete, rights-cleared human story mix (arm S) improve short-story
coherence and ending behavior versus continuing on the current recipe mix (arm C), at equal seen
tokens and equal compute, without regressing the fixed95/panel391 scorecards beyond tolerance?

## 2. Arms (matched)

| | Arm S (story) | Arm C (current) |
|---|---|---|
| Content | frozen-v2 story arm: 3,911 records / 999,615 supervised tokens (556 human-pd + 3,355 synthetic SimpleStories) | frozen-v2 control arm: 3,902 records / 993,777 tokens (current-recipe) |
| Start | D640 lineage checkpoint (pin TBD by lead; candidate: latest D640 continuation, not 81bf07a6 unless lead confirms) | same |
| Seen tokens | 1,000,000 (target_tokens in arm-summary) | 1,000,000 |
| Geometry | 131,072 tok/update (16×32×256); 1,000,000 ≈ 7.63 updates — **see §5 risk R1** | same |
| Scheduler/LR | identical per bundle.json for both arms | same |
| Eval | fixed95 own-NLL (base 4.03) + panel391 own-NLL (base 3.47) + story-ending held-out probe (bucket histogram) | same |

Frozen supplies (verified 2026-11-26, sha256 first 16 hex):

| artifact | sha256 (16) |
|---|---|
| frozen-v2/arm-summary.json | 454b356e0e46817f |
| frozen-v2/story-arm-v2.jsonl | e06a7e7201ccca9b |
| frozen-v2/control-arm-v2.jsonl | d429f3bb7c340980 |
| frozen-v2/human-pd-screen.json | 70ad75c2c76fad1f |
| source-samples/arl-panel-v1.jsonl (sealed eval, 60 items) | 2cad69920bdaeb43 |
| sealed-holdout-v1/fixed95_references.jsonl | 1679373d1f996bc2 |

## 3. Supply audit (this pass, 2026-11-26, read-only)

- Story arm: 3,911 records, 999,615 supervised tokens, 10 sources (8 Gutenberg/StandardEbooks
  human-pd editions + SimpleStories synthetic). Every record carries `license` + `license_locator`
  (CC0/MIT/public-domain with URL). Tokenizer sha pinned: 27ac228a… (b-913l8-d640 tokenizer).
- Control arm: 3,902 records, 993,777 tokens, single origin `current-recipe`.
- ARL sealed panel (2cad6992…) is **text-disjoint from both arms**: 0 of 3,911 story records and 0 of
  3,902 control records contain any ARL 120-char prefix. No training/eval contamination via ARL.
- fixed95 (1679373d…) is sealed and untouched; its 95 rows (G2B/DGN/RSV/SEL/EOS = 20/20/20/20/15)
  are eval-only in this prereg.
- Rights: human-pd rows carry per-edition locators; synthetic rows are MIT (SimpleStories HF card).
  No blanket licence claims. Decontamination against fixed95/panel391 not yet run (prerequisite §6).

## 4. Feasibility (CPU-only preflight result)

- 1M seen tokens per arm is trivially CPU-feasible as a **dry geometry/sampler check** (tokenize both
  arms, verify 1M target reachable, verify no >512-context rows; both arms already bucketed ≤448+).
- A full 1M-token fine-tune on CPU is **not** the preflight; it is the GPU run this prereg stages.
  The CPU portion is: (a) arm materialization + hash pin, (b) tokenizer run + token recount,
  (c) decontamination scan vs fixed95/panel391/ARL, (d) geometry check (131,072 tok/update ⇒ ~7.63
  updates for 1M — see R1: the arms are ~1 epoch each, so "1M seen" means one pass; confirm with lead
  whether 1M seen = 1 epoch here or a multi-epoch target).
- Est. CPU time for (a)–(d): < 1 h on the Mac Pro (3,911+3,902 short records; frozen 512-context
  tokenizer on WRX80 if preferred — no claim needed for tokenization alone).

## 5. Risks

- **R1 (update count):** 1M tokens / 131,072 tok/update ≈ 7.63 updates. Fewer than 8 optimizer steps
  makes arm-vs-arm differences statistically thin. Lead decision needed: raise seen tokens (e.g.
  10M = 76 updates) or accept 7–8 updates as a smoke preflight only.
- **R2 (synthetic share):** story arm is 85% synthetic (SimpleStories). The "clean human story"
  claim rests on 556 human rows (120,892 tokens, 12%). If the lead wants a human-heavy story arm, the
  supply must be re-drawn (more Gutenberg/StandardEbooks short works) — not done here.
- **R3 (starting checkpoint):** pin not fixed. 81bf07a6 is the shipped G2-B seed-1996 ckpt
  (arch e86cfa93); the D640 continuation lineage may be further along. Lead must pin the start ckpt +
  bundle before freeze.
- **R4 (eval power):** fixed95 has 20 N64-gate rows and only ~4 spec-fact rows; a 1M-token delta may
  not move 4.03 nats/token meaningfully. The story-ending probe (bucket histogram, label_delta
  0.0058 baseline) is the more sensitive arm discriminator.
- **R5 (reroute):** lead rerouted this bead from luna to sabi 2026-11-26 07:04 PST ("use local
  models"). This draft is local-model work (no GPU); if the lead prefers another lane at freeze time,
  this document transfers as-is.

## 6. Prerequisites before freeze (lead-owned)

1. Pin start checkpoint + bundle (R3) and confirm seen-token target (R1).
2. Approve arm S supply as-is or re-draw human-heavy (R2).
3. Decontamination scan (fixed95/panel391/ARL/known web) on both arms' full text — CPU, ~minutes.
4. Freeze: lead signs this file (or a successor), assigning the bead to a GPU lane with a 4090 lease
   per owner policy.

## 7. Decision rule (proposed)

Run both arms matched; pick S over C only if story-ending bucket histogram improves (448-bucket
fraction) **and** fixed95 own-NLL does not worsen by >0.05 nats vs C **and** panel391 own-NLL does
not worsen by >0.10 nats vs C. Otherwise carry C. One sealed scorecard evaluation per arm, after.

## 8. Verification performed (2026-11-26, read-only)

- Hashed all six pinned artifacts (table §2); ARL prefix disjointness computed directly (0/3911,
  0/3902).
- Confirmed `556b54ad` (retro_mix) is an ancestor of main; curriculum spec retro target 3500/10000
  bp read from this checkout.
- fixed95 re-read: 95 rows, panel mix 20/20/20/20/15, spec-fact rows counted (4).
- No files mutated; no GPU touched; no bead claims changed.
