---
slice: OPR.99.0.3.2
candidate_sha: 1ee6b6fdd1c26ab3ec8010187779c9b7c9921820
artifact_type: qa
verdict: CONCERNING
money_evidence: Analytic body PI wins only when actual N_emit > K+1; full timing
  and quality remain unmeasured.
evidences:
  - "1"
self_check: I re-derived the six B/K body byte and MAC cells from the stated
  equations and checked the corrected N_emit threshold; the note clearly
  separates analytic hypotheses from PHYS evidence and leaves timing/quality
  unproven.
---

The committed BD-16K addendum supplies the B16/B32 × K2/4/8 denoise-plus-clean-pass screen, all-position head work, a masked-head refinement, exact emission denominator and byte-only kill threshold. It is analytic only. The host-only falsifier checks complete counters, numeric/cache behavior and peak memory before any training. It grants no physical speedup credit to Pak timing or the diagnostic INT4 tile screen. Independent reviewer re-derivation of at least three cells remains pending.