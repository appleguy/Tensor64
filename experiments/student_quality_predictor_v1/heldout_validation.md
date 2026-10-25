# Holdout: evaluated before any candidate predictions

| Run | Actual | Predicted | Error pred-actual | Abs error | In train-LOO band? | Extrapolation |
|---|---|---|---|---|---|---|
| G2W1_C3p_3x2x2 | 3.2086 | 3.247694 | +0.039094 | 0.039094 | True | none |
| G2W2_COMBOnoC4_s1996 | 3.0155 | 3.021127 | +0.005627 | 0.005627 | True | none |
| CDB1_G4_s1996 | 3.1254 | 3.123345 | -0.002055 | 0.002055 | True | none |
| CDB2_G3L3_s1996 | 3.1532 | 3.151376 | -0.001824 | 0.001824 | True | 3-loop outside fit |
| G2W2_X0_s1997 | 3.1739 | 3.159020 | -0.014880 | 0.014880 | True | none |

ANALYTIC MAE=0.012696, RMSE=0.018915, max abs=0.039094 nats/token. Train-only LOO interval halfwidth=0.060000; heldout coverage=5/5. Shared data/seed and correlated runs make this a limited test, not a statistical guarantee.
