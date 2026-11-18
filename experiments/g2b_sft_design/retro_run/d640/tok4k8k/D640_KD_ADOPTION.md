# D640 sealed CE vs KD gate (t-train.41)

**Decision: NO-GO. CE stays incumbent.** `python d640_kd_gate.py` prints the first missing receipt: `challenger.teacher.tokenizer_sha256` (teacher LFM3 `7e226e34...` != student 8K `4918b865...`; ce051b957 pins cover only the student panel, and prefix audits refute LFM3 nesting, so same-byte support is not event probability).

Later missing receipts, in gate order: teacher checkpoint + chat-template sha; same-context ID->event partition sha; certified full-head unfiltered top-K rank/tau receipt (88fda630f bound needs it; legacy caches have rounded logprobs and no certified map); trained base/control/challenger checkpoint shas; fixed exposure (text bytes, optimizer steps); training-row hashes for leakage check.

Recipe (`d640_sealed_kd_recipe.json`): control = 8K LFM3 CE (KD off), challenger = one arm, same base, `sft_open.py` flags, seed 1996, 2 epochs, final checkpoint (no best-of), same records/steps/text bytes, KD w=0.5. Panel = ABI v2: 486 rows, 76,355 answer bytes, manifest 5d269974. Target event = certified common-byte event under the teacher's own tokenizer incl. REST; a tokenizer-matched teacher is the first thing that would unblock it.

Pass guards (pooled, paired via `compare_bpb_pair.py`): BPB gain >= 2.0%, bootstrap CI lower > 0, neither panel regresses, clean-end delta >= -2 pp. Otherwise keep CE.
Lease trigger: only when the static gate is clean AND paired evidence passes -> request a formal GPU lease for a new-seed confirmation of KD adoption. No lease/GPU command is issued by this tooling.
Test: `pytest test_d640_kd_gate.py test_compare_bpb_pair.py` (27 pass).
