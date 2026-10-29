# Progress — Lightning teacher match

> Durable acceptance state for this mission. In-process steps belong in the
> working agent's todo tool. See the `mission-slice-sop` skill and the
> conventions SSOT (`docs/reference/sdlc-conventions.md` in the repo,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Acceptance

- [ ] Scope complete (all slices shaped)
- [ ] Implementation in progress
- [ ] QA / review pass
- [ ] Merge / ship

## Routing
- **Supersession (2026-10-29):** The owner lifted the operational leakage hold for existing Lightning work at 06:06Z (SCO-109 interaction `781850e2`) under owner-accepted residual risk. The historical “hold stays OPEN” statements below describe the earlier review state; they are not a current work gate. Keep results `UNCLEAN / owner-accepted residual risk`, and exclude held-out and locked evaluations from training.
- Slice 04-eval-integrity: proof 1 of 2 covered. t64-training's disjointness receipt (commit 950ec856) was reproduced exactly by t64-reviewer (220,228 decodes matched; counts and HMAC sidecar match; qa proof `slices/04-eval-integrity/proof/qa-disjointness-rerun-reproduces.md`). Leakage hold stays OPEN and the teacher comparison UNCLEAN: train M1 11 docs/10 items/15 pairs and M3 287/64/419, selection M3 2/2/2 are candidates with no disposition yet. t64-training then dispositioned all 299 candidates (commit 94eb2ca4): 297 train and 2 selection documents excluded, clean train 218,963 documents / 223,150,977 tokens, pretraining-window MinHash pass found zero (HOST). Hold stays OPEN. t64-reviewer then independently REPRODUCED the dispositions (299 excluded, clean-membership hashes match, MinHash zero over 3,292,752 windows; evidence in its RESULT.md and `tmp/t64-reviewer/`). Still open: the old General-root 178 + 4 hits cannot be mapped to current membership (the pinned sidecar 9641f221 is absent), semantic or source-family overlap, SFT overlap, and final confirmation and lockbox membership. Proof 2 (freeze GO/NO-GO from t64-reviewer plus a second vantage) waits on the owner selecting the exact screen and data.
- Owner direction (10-27, slices 01-teacher-quant-cache and 02-tokenizer-match): Lightning is the selected teacher; Qwen is out. Focus is (1) the best 24 GB quant with optimized throughput, (2) the 16K tokenizer matched as closely as possible to the teacher, then (3) adapting the teacher to it.
- Owner direction on running the 4090s (10-27): t64-training is the WRX-authorized operator of the two 4090s (acts autonomously; wrx-lead stays authority for reboots, power, driver, BIOS, hardware stops, the 3090 and GLM). Durable config: operator-agent row qitem-20261027180816-b9b88b7afd96b2e5 (access path, CRAFT files for t64-training and wrx-lead, delivery verified); wrx-lead informed (qitem-20261027180816-156b8adc3365b2e5); t64-training directive (qitem-20261027180816-b5b781739ed288b7). wrx-lead reports WSL has three distros, Linux CUDA unverified.
- Slice 01-teacher-quant-cache: the quant frontier job (brief on row qitem-20261027175548-2fbb42f45d8bd3c5, extends qitem-20261027170835-10caee218e033c69) now runs as t64-training's work once the access path is confirmed: start time, fit, quality loss against BF16 and speed per candidate; working tolerance 0.030 bits per byte, 0.010 preferred. The cache half goes to t64-training afterwards.
- Slice 02-tokenizer-match: t64-training holds tokenizer design match then the adaptation start package (row qitem-20261027175548-32f13962a2786b71, urgent, ahead of the slice 04 disposition row). The adaptation itself runs on the GPU only after wrx-lead picks the quant and admits it.
- Slice 03 follows the first Lightning measurements.
