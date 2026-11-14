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

Cause (revised below by the lead's two follow-up checks): **no chat supervision to speak of**, not a template or decoder bug. Control IDs and template are correct (ABI check passes, answers decode clean). TRAIN NLL equals DEV NLL, so the SFT answers were not fit; EOS is near untrained (NLL 8 of 9.7), so greedy never stops and loops confidently (mean top-1 prob 0.58). The sampler worsens it (greedy 0/20 vs penalty 1.3 at 7/20 in g2a) but cannot fix a model that never learned to stop. Next levers: b-913l.3 SFT data scaling with EOS-supervised answers, then b-913l.5 sampler.

Clip logging: `prompt_clipped` now flags any step where the window slid past prompt tokens (was: prompt longer than context only); `prompt_tokens_evicted` added; test added (commit 140e4053). No eviction occurred in this run.

## Follow-up checks (lead request, same day)

Sources: WRX80 E:\Tensor64\g2b-runs-compiled\seed-1996-main (progress.jsonl `g2b_production` counters, run_meta.json) and seed-1996-sft (g2b_sft_skipped.json).

1. **EOS is a label, but almost no chat reached the model.** The 81bf07a6 file is `final.pt` of the MAIN run (decay phase, step 21900), not an SFT output. The separate SFT stage was skipped: `g2b_sft_skipped.json` reports status skipped, 0 available windows, 0 updates ("fewer than 16 full updates"), `stable_chat` = none. In the main-run decay phase the counters end at: chat_targets 198,912 of 429M decay targets, chat_eos 4,924 (EOS counted as a supervised label), unique chat targets 49,728, realized chat share 0.046% (design ratio was 22.5%). So the loss mask does supervise EOS in chat spans; the failure is exposure: ~4.9k EOS labels in 2.87B tokens, with general-text documents ending EOS inside a different distribution. No masking bug was found in the counters; the code path `templates.chat` supervises the final EOS. I did not re-run the trainer's window-cut path.
2. **Actual shipped SFT manifest: none exists.** The SFT stage had zero windows, so there are no SFT record IDs to score. The only chat the model saw is the decay-phase chat draw (49.7k unique targets, record IDs not exported in the bundle: bundle.json carries no chat-store path). TRAIN-vs-DEV NLL parity (4.04 vs 4.00) therefore means the admitted-pool answers were never trained on, and says nothing against the SFT data.

Revised cause: the shipped checkpoint is effectively a base model with a trace of chat (0.046% of decay targets, SFT skipped). Next lever is real SFT with EOS-terminated chat (b-913l.3), not data scaling of an existing SFT, and the decay chat ratio shortfall (0.046% vs 22.5% design) needs its own root cause in the production mixer.
