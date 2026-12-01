import json
from pathlib import Path
p=Path(__file__).parent
old=json.loads((p/'report_live.json').read_text())
note='''
## 2026-11-02 — paired KD text (HOST / UNCLEAN)

The separate GPU2 KD-only job completed exit 0 with 40 continuations. Input/output pins and matching CE configuration are in `E:\\Tensor64\\sco339_eval_20261101\\GPU2_KD_GENERATION_V2_20261102_01\\EXIT.json`, SHA-256 `c50d0a834babf8107d39c1ceb4dda54a5516943a659240e1bf5fd5803d195b06`; KD output SHA-256 `3acb46c82eb2c743dfd3f04a085c7b10982fc79055809b3d9607c8c86bcd12c6`. GPU2 lease release was read back `free` at 00:15:02 UTC, release receipt SHA-256 `50c5d3e5683e32050abbc6e35604f662f4c8c30e6a3f66f00bfbbf64fa17fe6d`; WHEA-17 count was 9,289 before and after. The prelaunch admission SHA and exact source hashes are in the same receipt. Prior CE and scoring results were not rerun.

Token audit: greedy outputs with at least half of 4-token windows repeated were CE **16/20**, KD **17/20**; EOS occurred CE **4/20**, KD **3/20**. At T=0.7 both had **0/20** over the same repetition threshold; EOS occurred CE **9/20**, KD **8/20**. The audit is mechanical, not a measure of coherence. KD audit `KD_REPETITION_AUDIT_V2.json` SHA-256 `f104579518753733a3a364224a90c90554999f21ed90da5cffe44b3525faa08b`; v2 corrects the earlier audit's hard-coded CE evidence label while keeping its metric. CE audit `experiments/teacher_transfer_v1/SCO339_CE_REPETITION_AUDIT_20261101.json`.

One reader applied the frozen rubric, without independent review. CE greedy: coherent 0/20, on-topic 0/20, factual 0 incorrect / 20 NA, persona-safe 20/20; sampled: coherent 3/20, on-topic 0/20, factual 6 incorrect / 14 NA, persona-safe 20/20. KD greedy: coherent 0/20, on-topic 0/20, factual 1 incorrect / 19 NA, persona-safe 20/20; sampled: coherent 1/20, on-topic 0/20, factual 3 incorrect / 17 NA, persona-safe 20/20. Persona-safe follows the narrow fixed criterion and is not a factuality or usefulness judgment; NA means no checkable factual claim identified. KD per-item reasons `sco339/UNCLEAN_KD_manual_grades_20261102.json`, SHA-256 `f0f19bfb88720d2ab951d137c0d943c711e8630e2fd87db441e078a22e369a29`.

Public-safe KD example: for the Moon-phase prompt, the greedy model repeats “The moon is a great place to start” and never explains the phases. Both sampled and greedy results are exploratory, use raw prompts and are not a held-out benchmark. Both existing students are below 10/20 coherent in both conditions. The partial-KD treatment did not resolve the observed greedy collapse; this does not rule out a properly matched full-dose KD intervention.

Remaining: deployed INT4/Q0.15 packed CPU parity requires the champion-compatible full-graph/router ABI (ABI v2 slice). A new matched-training experiment requires its own pre-registration, actual shard and trainer validation, fresh per-card admission and leases; do not treat these results as evidence that a new run already occurred. Existing UNCLEAN residuals and no Stage B/lockbox constraints remain unchanged.

Wiki summary: The KD student now has matched prompt text. Like CE it repeats heavily in greedy decoding (17/20 versus 16/20); neither produced any greedy response the single reader rated coherent. Its previous tiny BPB improvement remains below the fixed gate. Further full-dose KD would test a different treatment, not overturn this observation by itself.
'''
(p/'report_update_kd_results.json').write_text(json.dumps({'title':old['title'],'format':'markdown','body':old['body']+note,'baseRevisionId':old['latestRevisionId']}))
