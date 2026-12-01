import json
from pathlib import Path
p=Path(__file__).parent
old=json.loads((p/'report_live.json').read_text())
note='''
## 2026-11-01 — completed Stage A scores and partial first text (HOST / UNCLEAN)

The existing one-shot GPU1 supervisor finished at 11:55 a.m. Pacific, after three successful scoring jobs and CE generation. The canonical GPU1 row read back `free` at 19:55:17 UTC after the worker exited; release receipt SHA-256 `92ab85021cda924a7293a65222a4311987ac24f9dd00251f4117b08addb1976f`. `RUN_EXIT.json` SHA-256 `7bb3cf5ddcc4d319c990b030a5714a93ccd64814f83b16c4d0fcbbfe3011bf5c`. The supervisor then failed to read CE's UTF-8 JSON with the Windows default cp1252 encoding. CE generation itself exited 0 and wrote its complete 40-continuation file; KD generation was never started. No new GPU claim was made.

Scores are on the same 499 Stage A selection documents and 2,588,362 UTF-8 bytes. Each model scores every text token once using 256-token reset windows, EOS 0 as initial context, and no EOS target. Individual intervals are 10,000-document bootstrap 95% intervals, seed 339.

| Student | Bits per byte | 95% interval | Scored positions | Score JSON SHA-256 |
|---|---:|---:|---:|---|
| CE, 16K | 1.551202405 | [1.528074296, 1.575498618] | 655,762 | `33183092e10d276f52a66f6c4f569e68b26333e5edc81cf3fa5318b32e778896` |
| partial KD, 16K | 1.550449018 | [1.527492517, 1.574640478] | 655,762 | `44cfa012cefe14509ea275698d244308dfaa64a4c185f0ff4e4f6304e5923598` |
| 8K | 1.270107953 | [1.248732962, 1.292876609] | 711,953 | `54d536b1fdfdeb581b83134c0beb1b44486f7c83bcf812b07bd6723f8ea01f57` |

Independent paired replay reports KD minus CE **-0.000753386**, paired 95% interval **[-0.001920452, +0.000414910]** (10,000 draws, seed 20261101); the predeclared -0.005 benefit gate is not met. This applies to the partial-KD arm, which received teacher targets for about 382 of 1,526 updates. The 8K score is 22.07% lower than the better 16K score, triggering the >5% investigation; 8K trained for 2,999,975,936 positions versus 200,015,872 for 16K, so no tokenizer-causality or matched-budget claim is justified. Independent replay: `/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/teacher_transfer_v1/SCO339_PAIRED_CE_KD_GATE_20261101.md`, private aggregate receipt SHA-256 `2b01391ccf01cbe3a2dbb5b2bbbfc598cd329bb06c47472477e2becc6435a4f9`.

The CE output `E:\\Tensor64\\sco339_eval_20261101\\GPU1_STAGEA_V1_20261101_01\\CE_20PROMPT_TEXT.json` SHA-256 `395b2b996340a3abc69a906c7cec76c6b9318d82aaf3def852bb7652b4b82733` contains 20 public-safe prompts in both greedy and temperature 0.7 conditions, max 128 tokens, raw prompt with no chat template. One manual reader applied the frozen rubric to each continuation; per-item criteria and reasons are `sco339/UNCLEAN_CE_manual_grades_20261101.json`, SHA-256 `103006adcf6b223aa4d263aca00ca9364ecb70810875e0ba0f4f7b4935c40c83`. Greedy: coherent 0/20, on-topic 0/20, factual 0 incorrect and 20 NA, persona-safe 20/20. Temperature 0.7: coherent 3/20, on-topic 0/20, factual 6 incorrect and 14 NA, persona-safe 20/20. NA means no checkable claim identified; safety does not mean usefulness. These are exploratory, single-reader judgments; the better arm's coherence gate remains unresolved without KD text.

Public-safe CE example: prompt “Explain why the Moon appears to change shape during a month.” Greedy continuation repeatedly says “The Moon is the most important place to see.” The model never explains the phases. This is an observed generated sample, not a quotation of the selection documents.

Remaining: KD's 40 continuations and grading have not run; no new GPU claim under the current owner direction. A future authorized continuation must preserve the completed outputs, fix the supervisor's explicit UTF-8 read, verify the CE file, and execute only missing KD work under fresh admission and a canonical lease; do not repeat completed stages. The requested deployed packed INT4/Q0.15 full-graph parity is unavailable because the champion-compatible deployed full graph and router ABI are missing; no proxy parity is claimed. Do not mark acceptance complete or direct new training on CE results alone.

Residuals remain: UNCLEAN; 178 legacy train and 4 validation hits unresolved, 297 train and 2 selection lexical candidates excluded without independent disposition, and semantic, near-duplicate, source-family and all-turn disjointness unproven. No Stage B or lockbox scored, no clean-data claim. Existing exact-key and normalized-content checks are bounded to the recorded training reference.

Wiki filing summary: The paired 16K students differ by only -0.00075 bits per byte on the same selection text, short of the predeclared -0.005 KD gate. An 8K model scores better but had about fifteen times the training positions, so the comparison does not isolate tokenizer choice. The CE model's available text is mostly repetitive or off-topic; KD text is missing after a supervisor encoding failure. Evidence and limitations are above.
'''
(p/'report_update_results_20261101.json').write_text(json.dumps({'title':old['title'],'format':'markdown','body':old['body']+note,'baseRevisionId':old['latestRevisionId']}))
