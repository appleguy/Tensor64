# b-913l.2: why 81bf07a6 chat fails (CPU, 16 TRAIN-pool + 16 DEV items, greedy 64 tokens)

Script `diagnose_chat.py`; per-token logs (top-5 ids/logits, P(EOS)) in Tensor64-Private/working/b-913l2-20261114/diag.jsonl.
TRAIN = admitted SFT pool turns (may not be exactly the 1,280-update SFT set); DEV = fixed95 question + neutral reference.

| check | TRAIN | DEV |
|---|---|---|
| teacher-forced NLL/token (template as trained) | 4.04 | 4.00 |
| teacher-forced top-1 hit | 0.30 | 0.28 |
| median rank of EOS after the gold answer | 211 | 371 |
| NLL of EOS | 8.04 | 8.52 (uniform = 9.70) |
| greedy stops at EOS/EOT | 0/16 | 0/16 |
| greedy answers with a repeated 4-gram | 16/16 | 16/16 |
| control tokens in output | 0 | 0 |
| prompt tokens evicted during 64 tokens | 0 | 0 |

Template ablations (no BOS, EOT to EOS, no ASSISTANT marker) move NLL by under 0.5 nat in either direction.

Cause: **undertrained for chat (data lever)**, not a template or decoder bug. Control IDs and template are correct (ABI check passes, answers decode clean). TRAIN NLL equals DEV NLL, so the SFT answers were not fit; EOS is near untrained (NLL 8 of 9.7), so greedy never stops and loops confidently (mean top-1 prob 0.58). The sampler worsens it (greedy 0/20 vs penalty 1.3 at 7/20 in g2a) but cannot fix a model that never learned to stop. Next levers: b-913l.3 SFT data scaling with EOS-supervised answers, then b-913l.5 sampler.

Clip logging: `prompt_clipped` now flags any step where the window slid past prompt tokens (was: prompt longer than context only); `prompt_tokens_evicted` added; test added (commit 140e4053). No eviction occurred in this run.
