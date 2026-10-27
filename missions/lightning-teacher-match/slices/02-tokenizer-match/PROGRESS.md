# Progress — Tokenizer match

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

Train-only Stage 1 occurrence ranking, Q16 re-encode and Q16 alignment are complete (`HOST`, CPU). The legacy 178 train hits plus four validation hits remain unmapped, so the vocabulary comparison stays provisional and all teacher comparisons remain UNCLEAN. No Lightning teacher-logit/probability score or Dory copy-only T0 rerun has been produced. The Stage A panel roles remain proposal-only; the slice04 receipt still lacks legacy-hit disposition and final confirmation/lockbox membership. The checked Mac `heavy-model-slot status` reports an inactive Qwen MTPLX engine still resident; to honor the one-heavy-model limit and preserve that service, Dory was not loaded. Next: when the Mac model slot is clear, run only the pre-registered no-training Dory T0 if its selected evaluation input is available, label any result UNCLEAN until slice04 closes, then write the tokenizer recommendation and proceed to the Stage 2 builder/request. No Stage 2 or healing run has started.

## Outcomes

- `HOST`: clean04 processed 218,963 eligible Q16 train documents (297 current M1/M3 exclusions), 897,138,352 UTF-8 bytes, in 567.5 s. Reference-1888: 4.0243 bytes/non-special token, 86.8691% aligned rows, 88.5132% selected teacher-token occurrence share. Global-mass: 4.2136 bytes/token, 91.0840% aligned, 93.3861% occurrence share. Merge-closed: 4.1284 bytes/token, 89.1696% aligned, 90.7918% occurrence share. These are a Pareto tradeoff; occurrence share is train-text token occurrence coverage, not Lightning softmax probability mass. Group-balanced-mass could not be built because per-document source-group membership is absent from the current export. Evidence: `/Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_tokenizer_stage1_v1/train_only_clean_04/stage1_train_receipt.json`.
- The sensitivity rerun was skipped because no pinned locked-prompt text input was available in the scoped set and the legacy sidecar is absent. This does not resolve the 178 train/4 validation mapping or close the leakage hold. No candidate-specific teacher probabilities, Stage A alignment, Dory T0 paired bootstrap, final tokenizer recommendation, or Stage 2 package has been produced.
