# T-41 pre-run prediction — UNCLEAN, CPU only

Prediction committed before checkpoint evaluation or SVD. The frozen A2 output
matrix will lose quality below full rank: expected BPB penalty versus full rank
is >0.03 at r64, >0.01 at r128, and smaller at r192/r256. I predict r192 improves
on r128 by at least 0.01 BPB, but cannot recommend it without a G3 stretch fit.
These are hypotheses, not measured numbers. No training is performed.

Checkpoint: original A2 MoE `5855afc1…aff83`, at WRX
`T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\final.pt`. Verify the full SHA in
`run.py` before loading. Only this file may be copied from WRX. The frozen
8K tokenizer is already local (`1e2fcb26…cb66`).

Method: retain the original full-rank input embedding and model body, including
the checkpoint's effective QAT weights. Compute the thin FP64 SVD of the
effective output weight (V×d), project to r64/128/192/256/512, and evaluate FP32
logits without requantizing the factors. Include the unmodified full head as
a baseline; r512 must reconstruct it numerically. Cache shared body features
for teacher-forced BPB. This isolates post-hoc output truncation, not training
a low-rank model, changing the input table, or quantized factor deployment.

DEV fallback (SCO-873 is not landed): deterministic 64 whole documents from
the original G1 `val_general` view, seed 41, 32–512 text tokens, 128–2048 UTF-8
bytes, round-trip exact under the frozen tokenizer. Exclude lockbox-hit
membership, any matching training-view document hash or near-duplicate cluster,
and duplicate DEV content. The view must select holdout bit0 and training must
exclude it. Record matching root/view hashes and the checkpoint's training
binding; if that binding or the split proof fails, report a blocker rather than
call the data held-out. No lockbox text or scores are read. Existing Q16 tuning
is unsuitable because it samples outside the Q16 export but inside G1 TRAIN.

BPB: each full document is scored with independent 256-token windows, EOS0 as
the initial input, no EOS target, every text token exactly once. Divide total
NLL bits by original UTF-8 bytes. Report paired document-bootstrap percentile
95% intervals, 10,000 resamples, seed 41, for BPB and differences from r128.
Intervals describe this small DEV sample, not training-seed variability.

Generate the existing 20-prompt rubric panel for every head at T=0.7, seeds
339000+prompt index, raw prompts, no top-k/top-p or repetition filters, maximum
64 new tokens, stop at EOS0. Save tokens and text privately. This shorter cap
is suitable for the current short-answer mission; it differs from SCO-339's
128-token panel. Generation is diagnostic, not independent factuality grading.

Cost V16K, d512, r128/192/256 with t64calc and the existing tiled INT4+2-byte
scale contract. Label all costs ANALYTIC (or SIM if Tick is used), including
RDRAM residency assumptions, cart backing, head MACs and ms/token. Compare
against G3 stretch 8,357,228 B / 1,000 ms/token. A higher-rank recommendation
requires >=0.01 measured BPB gain and a demonstrated complete stretch fit;
otherwise keep r128 provisional and name missing evidence.
