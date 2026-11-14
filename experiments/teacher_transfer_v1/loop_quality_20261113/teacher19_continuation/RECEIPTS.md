# Retained pair receipt preflight

Read-only remote preflight using the separately staged `T/Tensor64/b-vi34-sqresume/teacher19-verifier-9b332cfc/teacher19_verify_receipt.py`. Original recipe, manifest and verifier remain unmodified. All manifest entries, source tree, staged imports, original start hashes, source-bound run/config/four-input identities, journal, counters and checkpoint bytes passed the corrected verifier. This binds on-disk sources, not loaded-bytecode identity.

- Recipe `d1144a9f9d2ec1ca3b045d71b535dc720f3b61a7ba76e3eeb169fbc4f2a9d482`; manifest `627c0553a3f25bcb40f54c87046617c0df243c5acf16bd6e38609cc3d3056f37`; separate verifier `9b332cfc5a0dea7113a6c1e1d24a6e831e85ddd3e50f27b9e5b7eb700bb87588`.
- Qwen run `t19v2.sqqwen.seed19.sqqwen19.gpu0.ztO9ZnoS`; start `851e808af1e534ab56a90b0465d88604686d301b968edbe9e2c0977d5411dc71`; final `6b68ade24dc55802f73ca12abb0371f48cf637eea6b513a3b4c1a303ee641878`.
- Nemo run `t19v2.sqnemo.seed19.sqnemo19.gpu1.EHZKycWr`; start `c4aaf81664f09437cbbba5d42da87e5abadf2ecf22274099d2d49a0beffc6ea1`; final `afa00319ecdd0330b263ae3e2406ae00b92654b29023af02152e3395b5e1476e`.

No continuation admitted: old item claims and ERROR history preserved. The separately verified finite notifier, fresh launch-time lease/vacancy/space guards and continuation implementation are still required. No export, panel, correctness, winner or equivalence result is claimed. Re-run the preflight and all admission guards immediately before any continuation; this receipt is not a launch authorization.

## Checking destination output files

Run `check_outputs.py ATTEMPT_ARM_ROOT sqqwen --panel-source PINNED_SFT_PANEL_X
--loop-questions PINNED_LOOP_QUESTIONS` (or `sqnemo`) with the copied original
panel script and question file. Both input hashes must match the original
teacher19 manifest. This is a CPU-only check and does not import Torch or run
generation. Its JSON result contains file paths, sizes and hashes, not answers.

The checker validates export hashes, generation fields and token bounds,
per-kind/all aggregates, the general/history panel layout, matching t75/greedy
prompts, and all 400 loop questions in their original order. Empty JSON objects,
truncated panels and unrelated same-size question sets are rejected.

The producer does not record checkpoint/runtime identity in its panel outputs.
These checks therefore do not authenticate which model or invocation produced
the generations; the continuation owner still must bind commands and outputs
to the verified original inputs and destination attempt. Held-out selection and
reference correctness also remain separate. A passing structural check is not
teacher quality, admission, GPU fit or a completed evaluation.
