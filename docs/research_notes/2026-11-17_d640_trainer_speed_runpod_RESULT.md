Incomplete: FINAL Extra High Web round could not run; no Remote Desktop Commander/PaperclipWeb tool is available in this session.

## Verdicts (pre-final-web; synth and price snapshot prepared)
1. Highest-priority measured-path experiment: sampler-preserving B16×GA32→B32×GA16, expected +8–30% (hypothesis, no GPU A/B); second Dynamo recompilation limit 8→32, expected 0–12% (hypothesis). D640 baseline on WRX80 GPU2 RTX3090 at owner-selected 270W is 51,391.6 tok/s; direct T1 profile reports 100-step diagnostics and CPU test only, not speedup proof.
2. Fleet: GPU2 3090 current; leave WRX80 GPU0/1 untouched. Use W680 3090/3070 for independent concurrent arms, not heterogeneous sync DDP; M5 for preprocessing/debug, not CUDA training. WRX80 has no Intel E-cores; data I/O was not bottlenecked in the profile.
3. RunPod current Secure/Community $/GPU-h: 4090 .89/.34; 5090 1.39/.69; H100 PCIe 2.89/1.99; H200 5.29/3.59; B200 7.99/5.98. At a deliberately flat D640 rate of 51,391.6 tok/s (sensitivity, not assumed hardware equivalence), secure cost is $4.81, $7.51, $15.62, $28.59, $43.18 per billion tokens, respectively. Small-model external LLMQ 4×4090 result is 52k BF16 / 71k FP8 tokens/s, implying $19.02 / $13.94 per billion at four secure 4090 list price; not D640 or RunPod measurements.
4. Owner pick: keep local 270W; run checkpoint-fenced coalescing/recompile A/B; only then a short Secure 4090 cloud pilot with owner budget cap, checkpoint restore, and live quote. Do not rely on spot rates or combine heterogeneous GPUs for one step.

Sources: [RunPod pricing](https://www.runpod.io/pricing), [4090](https://www.runpod.io/gpu-models/rtx-4090), [5090](https://www.runpod.io/gpu-models/rtx-5090), [H100](https://www.runpod.io/gpu-models/h100), [H200](https://www.runpod.io/gpu-models/h200), [B200](https://www.runpod.io/gpu-models/b200), [LLMQ paper](https://openreview.net/pdf?id=nEev1u9Kzm), [LLMQ code/results](https://github.com/IST-DASLab/llmq), local measurement `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-train-perf-20261115/RESULT_T1.md`.

Source corpus: 212 unique opened-source records in `SOURCES.tsv` (208 prior harvested records plus four new unique primary URLs); final opened pages are saved as `sources/S251.md`–`S258.md`.

Integration: `b-imbdp` (assigned `t64-train-perf`); synthesis path `/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-11-17_d640_trainer_speed_runpod.md`; M1/Web review not established in lane state, final Web round blocked by missing Remote Desktop Commander/PaperclipWeb access.

Next-difficulty: 4.0 — reconcile the requested final Web review and integration handoff, then evaluate matched performance evidence already owned by the trainer lane.
