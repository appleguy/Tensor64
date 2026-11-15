# Mac probe: student training and teacher speed (b-913l.8)

Student = `architecture_ffnA.json` (repo model code `t64cs_hybrid.py`), random init, QAT on, seq 256, AdamW, fp32 on MPS. The 81bf07a6 checkpoint/bundle.json were NOT reachable (WRX80 is now Linux; E:\Tensor64 run dir gone), so no real-weights run. Dense core is 83.0M params (Engram off). A 352M-param Engram variant was also run (engram_v2 config dropped, so not the real 805M-slot table).
M5 Max was loaded the whole time: Tart VMs running, load avg ~12. Mac Pro was idle.

| host | backend | workload | tok/s | memory | fallbacks |
|---|---|---|---|---|---|
| M5 Max 128G | torch 2.15 MPS | dense core, bs16 | 4.3k | 1.3 GB | PYTORCH_ENABLE_MPS_FALLBACK=1 set; no fallback warning seen |
| M5 Max | MPS | dense core, bs64, 40 s | 4.9k | 1.3 GB | none seen |
| M5 Max | MPS | dense core, bs64, **660 s sustained** | 4.9k avg (5.0-5.15k at 1-4 min, 4.75-4.8k from 7 min: ~7% drop) | 1.3 GB | none seen |
| M5 Max | MPS | +Engram (352M params), bs32 | 4.4k | 5.6 GB | none seen |
| Mac Pro M2U 192G | MPS | dense core, bs64, 45 s | 17.2k | 1.3 GB | none seen |
| M5 Max | MLX proxy (dense 10 steps, no QAT, simplified experts) | | 27.8k | n/a | n/a |
| Mac Pro | MLX proxy | | 81.5k | n/a | n/a |
| M5 Max | llama.cpp Metal, Nemotron-3.5-Lightning-30B-A3B Q8_0 | pp512 / tg128 | 773 / 38.3 | 35.1 GB RSS | n/a |
| M5 Max | same | tg256 x40 reps (~4.5 min) | 37.9 +/-0.4 (no throttle) | | |
| Mac Pro | same | pp512 / tg64 | 1943 / 107 | 34.9 GB RSS | n/a |

Reference: RTX 3090 39.7k, RTX 4090 67.4k tok/s (full model, compiled).
Notes:
- torch.compile on MPS: not tested.
- Fallback to CPU not detected (no warnings), but not audited op by op.
- MLX rows are a proxy only (no QAT, dense stand-in for MoE routing), so upper bounds.
- Teacher = the Lightning-30B-A3B Q8_0 GGUF in /Volumes/NVM/Models/nemotron-lightning-q8. Not confirmed that this is the exact KD teacher.
- The Mac Pro beat the M5 3.5x on training and 2.8x on teacher gen in this contended state, so the M5 figures are a floor.
- A 35 GB GGUF copy is left on the M5 at ~/Models-Staging/nemo. venv on M5: ~/t64probe/venv. venv on the Mac Pro: /Volumes/NVM/AI_Agent_Runtime/venvs/t64-mac-probe.

**Recommendation: neither for student training (MPS at 4.9k-17k tok/s is 2-8x below a 3090 and lacks compile/QAT parity). Teacher work on Macs is viable: ~38 tok/s gen and ~770 pp on the M5 (sustained, no throttle), 107/1943 on the Mac Pro, so run continuous teacher generation / eval packs on the M5 and keep the Mac Pro off the critical path. Data admission/tokenization is the other safe M5 job.**
