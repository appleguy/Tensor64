# PREREG amendment: seed 1996 only (owner pivot, 2026-11-09)

The owner approved running only training seed 1996 for now (owner selector, recorded on Beads t-train, 2026-11-09 08:56 PT). This overrides PREREG.md lines 48 and 77, which require both seeds 1996 and 1997, both passing, and assign seed 1997 to Runpod.

- Arm A runs on WRX GPU0 with seed 1996 (compiled run root E:\Tensor64\g2b-runs-compiled\seed-1996-main, resumed at step 4,660).
- Seed 1997 runs only on a later owner request. Until then, "both seeds must pass" reads as "seed 1996 must pass", and results are reported as single-seed.
- The Cohen's kappa, checkpoint selection and failure actions apply unchanged to seed 1996.
- If the tokenizer study (t-train.8) picks a vocabulary other than p1_v1 16K, this run is the 16K baseline, and a new seed-1996 run starts on the chosen tokenizer.
