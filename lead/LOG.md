## 2026-11-05T07:37Z run ac008427 (SCO-864)
- Opened 43 private Tensor64 issues (owner-approved; the agent API had returned 404 on private issues in the open project).
- Guidance `inference:` gained the T64 student exemption (zagent c2e74967).
- SCO-339 closed with the G2 FAIL verdict. SCO-340 → blocked by 591/592. SCO-292 → blocked by 595. SCO-301/309/295/414 → backlog.
- SCO-864 runner goal set. Documents posted: decision-card, next-writes, plan-30d.
- Hit the per-run cross-issue cap (20) because two-step patches spent extra writes. The rest is queued.

## 2026-11-05T07:46Z run c604bddf (SCO-864)
- Applied every queued write: SCO-413 → 634; 396 cancelled; 488 done; 519/520 → 709; 302 → 869. Notes posted on 595, 299 and 585 (to Board).
- Filed SCO-868 (G2-A decoding, Training), 869 (G2-B design, Terra burst), 870 (INV2, Luna burst, blocked by 593), 871 (INV3, Terra burst), 872 (VR4300 sampler cost, DeepSeek) and 873 (P1 corpus admission, Training).
- SCO-638 accepted; r128/r192 prereg frozen at Tensor64 c49364bd (D1 Lightning16K b6f63c50; D2 fresh EVAL; behind G2-B; σ_seed ≤ 0.010 pilot gate).
- Flagged to Board: SCO-709's blocker SCO-753 is stale (753 is done); recovery 2a6a2d75 on SCO-414 has no backlog-compatible outcome.
- Lesson: the INV2 create went out without its blocker, which cost a patch. Build each create body once, with blockers inline. 18 of 20 cross-issue writes used.
