# G2-B synthetic CPU fixture receipt

Trainer and fixture implementation: Tensor64 `c1fc6abd`. This is provisional
CPU evidence, not a freeze, a production launch command, or an admission
receipt. The fixture creates synthetic TRAIN and DEV manifests deterministically
inside the test temporary directory; its TRAIN manifest hash begins `f99d3474`.
The tokenizer is the provisional T-50 candidate `8db1fa4a`.

Run from Tensor64 main:

```sh
env TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp /Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python -m pytest -q -s experiments/g2b_sft_design
```

Result: 22 passed. The source-bound synthetic chat sampler consumed one
250,000-label block with 5,000 EOS labels (2.0%). This was a separate chat
sampling audit using the same synthetic manifest as the optimizer test; it was
not 250,000 labels passed through the model. Document/chat mask and 256-byte
alphabet checks passed. The actual trainer completed four CPU fixture updates
with losses 9.6974, 9.7546, 9.7293, 9.7073 and gradient norms 2.911, 3.638,
3.717, 3.681. A pause after update 1 and continuation for three updates matched
the uninterrupted run in logged losses, replay state and final weights.
Validation used the separate synthetic DEV manifest, never `val.npz`.

With test-only thresholds of one unique label and a branch at completed step 2,
the trainer saved the unique-label checkpoint at step 1, saved and held the
branch at step 2, rejected an unacknowledged resume, and enabled Q15 on the next
update. The resumed fixture switches from the pinned stable to a separately
pinned decay manifest. Another pause during decay produced identical final
weights and replay state to an uninterrupted decay continuation. This exercises
boundary mechanics and phase changes on synthetic data; it does not verify the
production 5M/19,465 schedule.

In a separate 120-draw-per-phase synthetic mix test, stable consumed 7,168
general and 400 chat valid targets, and decay consumed 5,568 general and 1,650
chat valid targets. Both were within one 64-position window of their planned
95/5 and 77.5/22.5 ratios. Four-exposure caps persisted across phase changes;
record-content changes under an existing identity were rejected. These small
sample ratios are not measured production data.

The fixture is single-process, CPU-only and bounded to 100 updates. It does not
implement production-scale phase transition, actual 5M/19,465 boundary
verification, large-corpus replay, or admission and near-duplicate qualification. The
production G2-B launch guard remains in place; the cloud trainer has no fixture
path. Run the admitted-data canary after SCO-873 supplies admitted TRAIN and DEV.
