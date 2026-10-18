# Grade: GLM Flash (WRX80) P1 on the OLD request 2c4374f (superseded by bca62a9 rerun) - 2026-10-18

Useful (passes all four criteria). Key points:
- Noise estimate: val-NLL run-to-run SE ~0.010 (HYPOTHESIS) -> only L241 vs L240 (-0.0245) survives; corroborated by L242 vs L220
  (+0.0170, fewer rows worse). INT4 vs INT8 at matched rows: no detectable cost. MC600 uninformative between arms.
- Recommends deploying L241 config (INT4 1.5x rows, 4x64) and a **3-seed replicate of L240 vs L241** with thresholds:
  adopt 1.5x if pooled dNLL >= 0.015 and free-form >= +0.05. **Accepted:** seed override added to the queue (TRAIN_KEYS
  "seed"); wave25 spec `queue_long_v2_append_wave25_seeds.json` (L252 = L240 seeds 2027/2028, L253 = L241 seeds 2027/2028).
- Rule of thumb rows ~ tokens^0.4 (HYPOTHESIS). Its L247 test: L247 (1x, 2.8B, knowledge mix) val 3.1612 beats L241 by 0.0246
  but free-form .573 < .640 -> mixed; confounded by the data mix, as the answer itself notes.
- Watch item: L242 (0.5x INT8) IFps .075 vs L240 .025 (~2 sigma, fragile).
