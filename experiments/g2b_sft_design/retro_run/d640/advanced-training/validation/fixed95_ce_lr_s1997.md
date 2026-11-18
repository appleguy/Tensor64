# D640 seed-1997 CE learning-rate decision

GPU2 job 30 completed 2026-11-18T11:07:09Z, rc=0. It reused the retained
3e-5 CE checkpoint (`29fbf7cb97337c2d45dec23903c9d8ab429e898023b1224e1a9024ea42a260f6`)
and matched 23c's 1e-4 CE slice in seed, base, data, steps, panel, and
generation configuration. The paired comparator checked all 95 prompt
identities and accepted both completed answer bundles.

| Saved stopping outcome | CE 1e-4 (23c) | CE 3e-5 (30) |
|---|---:|---:|
| EOS / all | 53/95 | 40/95 |
| EOS / gate-labelled | 9/20 | 4/20 |
| EOS / other | 44/75 | 36/75 |
| Answer-cap / all | 42/95 | 55/95 |

Across the same 95 prompts, 21 moved EOS→cap, eight cap→EOS. The
lower rate had better teacher-forced answer NLL on both checked
panels, but worse reference EOS NLL (see `paired_ce_lr_s1997.json`);
the generated stop result is consistent with that EOS regression.
Keep the current 1e-4 plain-CE checkpoint as the stopping-first
development comparator and retain the lower rate as diagnostic only.
Do not treat either as a release candidate based on these data:
this is one seed, measures saved stopping rather than coherence or
correctness, and does not establish the formal EOS gate or packed-C parity.
