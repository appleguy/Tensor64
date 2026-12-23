# CDB training results · October 2026

These measurements used a WRX80 RTX 4090 and compiled PyTorch 2.14.1 unless noted. For December N1 scores, see [the training guide](SKILL.md).

Metric: fixed G2-val general NLL (seed 1996, n1024 per family, `val_rescore_g2_v1.py` on final.pt after check-train-val).
Lower is better. Seed noise 0.0026-0.0044; decision margin f = 0.0079 (wave40/41 used 0.0074). Throughput = marginal tok/s
window step 100 -> end (`rates41.py`), relative to the dense C4 control. Ledger = `docs/research_notes/ULTRA_DECISION_LEDGER.md`
entry title (search it).

## 650M-token screen (4,960 steps x 131,072 tokens, AdamW lr 2e-3, seed 1996 unless noted)
Control A2 = dense C4 base (3 groups x 2 layers x 2 loops, FFN 1344, Engram v2 12x) 3.1511; seed-1997 control A7 3.1489.

| Arm | Shape change vs control | NLL | Delta | Tok/s ratio | Ledger |
|---|---|---|---|---|---|
| CDB1 | 4 groups (4x2x2) | 3.1254 | -0.0257 | 0.80 | CDB1 VERDICT |
| CDB2 | 3rd loop (3x2x3) | 3.1532 | +0.0021 | 0.76 | CDB2 VERDICT |
| CDB3 | 5 groups (5x2x2) | 3.0990 | -0.0521 | 0.69 | CDB3 VERDICT |
| CDB3 s1997 | same, seed 1997 vs A7 | 3.1051 | -0.0438 | 0.71 | CDB3 SEED 1997 VERDICT |
| DMA_MOE8 | shared 672 + 8 x F672 top-1, cap 1.5 | 3.1227 | -0.0284 | 0.70 | DMA_MOE8 VERDICT |
| DMA_MOE14 | shared 672 + 14 x F672 top-1, cap 1.5 | 3.1248 | -0.0263 | - | DMA_MOE14 VERDICT |
| m1p0g0k1 | MoE14 + 8Q/4KV | 3.1171 | -0.0340 | 0.68 | DMA_FF_m1p0g0k1 VERDICT |
| m1p1g0k0 | MoE14 + per-loop K/V | 3.1255 | -0.0256 | 0.52 (2 GPUs busy) | DMA_FF_m1p1g0k0 VERDICT |
| m0p1g0k1 | dense + per-loop K/V + 8Q/4KV | 3.1387 | -0.0124 | 0.88 | DMA_FF_m0p1g0k1 VERDICT |
| MOE26T2 | shared 672 + 26 x F336 top-2, prev-token routing | 3.1204 | -0.0307 | 0.62 | DMA_MOE26T2 VERDICT |
| L24 | early accumulation ramp 2:600 (2 seeds) | 3.1566 / 3.1552 | +0.0059 mean | - | L24 VERDICT |

Read: every MoE row is on the 3-group base, so "MoE loses to CDB3" mixes MoE with 2 fewer groups (principal notes 528b3e3).
At equal base MoE wins by 3-4 f. The ramp leads early (3.676 vs ~3.80 at 83M tokens) and washes out by 650M.

## Optimizer
| Arm | Base | NLL vs AdamW control | Delta | Throughput | Ledger |
|---|---|---|---|---|---|
| L18e NorMuon* (`--optimizer normuon --lr 2e-3 --muon-lr-mult 2.0`) | CDB3 s1996 | 3.0769 vs 3.0990 | -0.0221 | 0.962 | L18e VERDICT |
| L18d NorMuon* | COMBO_C4 s1996 / s1997 | - | -0.0183 / -0.0105 | 0.964 / 0.976 | L18d SEED 1997 VERDICT |

## Architecture lifts that grew with tokens (vs X0 = 1 group x 3 layers x 4 loops, FFN 1024, Engram 1.5x rows)
| Arm | 650M Delta | 2.8B Delta | Ledger |
|---|---|---|---|
| C3' (3x2x2, Engram 1.5x) | -0.0867 | - | G2 2.8B WAVE PRE-REGISTRATION (cites wave40) |
| COMBOnoC4 (C3' + Engram 12x rows, FFN 1024) | -0.1201 | -0.1606 | G2 2.8B WAVE VERDICT |
| COMBO_C4 (+ FFN 1344) | -0.1357 | -0.1847 (2-seed mean NLL 2.9927 vs X0 3.1761) | G2 2.8B WAVE: COMBO_C4 SEED SPREAD |

Engram 12x vs 1.5x rows = COMBOnoC4 - C3' = -0.033 at 650M (one seed, ANALYTIC difference of two measured rows).

## Completed or pending (WRX export checked 2026-10-22 5:00 PM PDT; check ledger for formal verdict)
- CDB3 dense 10B tokens (spec `docs/research_notes/2026-10-21_cdb3_long_run_spec_v1.md`): completed 3:45 PM PDT,
  76,294 steps, exit 0, final.pt written. Final in-run validation is not a fixed-set rescore or A2 control.
- A2 pair at 3B tokens, CDB3-MoE (shared 704 + 10 x F640 top-1) vs dense CDB3: BOTH completed 22,888 steps, exit 0,
  final.pt written (MoE 11:13 AM, dense 4:25 PM PDT). Fixed-set seed1996/n1024 rescores completed17:17 PDT:
  general dense2.8857 / MoE2.8607, delta-0.0250 => **WIN** under frozen -0.0079 rule. Simplewiki2.6596/2.6255 and
  facts0.6404/0.6274 are secondary, not extra acceptance gates. Both check-train-val PASS (64 sequences, exact logged
  final-row reproduction); receipts were reconstructed from progress.json because originals were missing. Checkpoint
  digests and reconstruction caveat are in the A2 rescore ledger entry. Adoption still needs seed1997 and N64 gates;
  no second seed or further training is authorized by this result.
- Upcycle pair (ledger UPCYCLE PAIR PRE-REGISTRATION 7607acd): CDB3 10B step-25000 state -> MoE vs continued dense, 1B tokens each.
- KD data recording, cache generation and five-step training smoke exited 0; effectiveness remains unmeasured
  (plan `docs/research_notes/2026-10-22_kd_first_plan_v2.md`). Do not label the running U-MoE upcycle as KD without launch-flag evidence.

## CDB context as of October 22

The [decision ledger](../../../docs/research_notes/ULTRA_DECISION_LEDGER.md) records the arm IDs. These are historical measurements. The engine then targeted 1.0 to 1.5 generated pieces per second. The simulator names and schedule assumptions refer to the October engine.

- CDB3 used width 512, five groups of two unique layers with two tied loops, GQA 8Q/2KV, SwiGLU 1344, 128 positions, 8K vocabulary, 64-wide INT4 tiles and Engram v2 on SD. Its fast PI build held 835.50 ms per token on the console across three trials on October 22.
- At 650M tokens, increasing Engram from 1.5× to 12× rows improved loss by 0.033 in one seed. Only some schedules hid table reads. The hybrid NorMuon result covered this short horizon. The long runs logged at the time used AdamW.
- The G2 training view held 38.0B tokens. In 10B tokens, exposure was about 0.25 epochs of general text, 3.2 of facts and 2.9 of Simple English Wikipedia.
- Tick was the event simulator (`codesign.event_sim`). Sum was the older stage-sum model (`codesign/tools`, SIM v2.3). A bare SIM in a record before October 22 meant Sum. Preserve whether Tick was validated or extrapolated for that comparison.
- The fixed general evaluation used G2-val, seed 1996 and 1,024 samples. The small MC600 set was too noisy for those margins. The matched comparisons used equal tokens from a shared base and a separate warmup, stable period and decay for each arm.

Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11
