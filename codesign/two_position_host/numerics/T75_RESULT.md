# b-wza2: two-position T75 hybrid comparison

On 2026-11-13, a 240-second-watchdog CPU-only run compared two consecutive
T75 selections on the pinned 128-token prompt. Both sides selected **468,
1416**, with identical complete prompt/committed-token seen sets at each
step. The second input was 468. The host C outputs independently reproduced
previously saved logit CRCs `9e56d48b`, `671f6a47` and Q6 CRCs `c4913c6f`,
`4e1bd27b`. The C sampler and 32-bit integer rank-head accumulators were used
directly on both sides; selection and observations use the unmodified archived
`T75` implementation, including its signed int64 scores, ties and full seen
history. Each matching token was observed once before the next step.

The comparison's checkpoint side is a **hybrid**: ordinary INT4 QAT/q15
checkpoint body, full prompt forward from reset, with the last pre-final-norm
hidden vector passed through the archived C final normalization, Q13
activation quantization, exported rank head, and T75 sampler. The checkpoint's
ordinary QAT head itself does not emit the C integer accumulators. It would be
incorrect to cast its float logits to Q6 or call this ordinary QAT sampling.
The runtime side is the actual archived host C decoder, from reset. The two
internal decoder states are not known to match. There is no evidence of
physical-console execution or full checkpoint/runtime parity.

The first numerical mismatch already occurs at the first measured output:
pre-final-norm hidden element 0 is -9.75496674 on C and -9.85042286 on the
QAT body. The first Q6 index is also 0: -424301 on C and -424171 on the
hybrid; 16,374/16,384 integers differ, maximum absolute difference 2,335,
mean 477.0763. The hidden-vector maximum/mean absolute differences are
0.75767/0.08686; C-head float-logit maximum/mean are 0.04581/0.009054.
At the next step 16,372 accumulators differ (max 6,667, mean 1,358.9152);
hidden max/mean are 0.93427/0.07682 and head-logit max/mean 0.07037/0.01236.
Q6 magnitudes are not directly normalized error metrics: each side computes
its own activation scale. These observations locate a mismatch at this
boundary; they do not identify the earliest differing decoder operation.

At step 1, the ordinary trainer raw argmax and the C-head raw argmax on both
sides are 11252; T75 selects 1416 instead, and 11252 was in the prompt seen
set. This is a concrete example of why raw-argmax feedback cannot serve as a
T75 trajectory. There was no selected-token mismatch in the two-step bound;
the driver stops comparison if one appears.

For each step, feeding the host's own hidden vector back through the probe's C
normalization/head produced bit-identical hidden, Q6, logits, seen bits and
winner. [verify_t75_capture.py](verify_t75_capture.py) independently rebuilt
the complete seen bitsets, ranked the captured Q6 using signed int64 T75
factors and lowest-ID ties, and checked both CRC pairs. The existing sampler's
independent integer-oracle test also passed 3,550+ cases; the tested sampler
source hash is identical to the archived source. These checks validate the
bridge and captured history, not equality of decoder states.

[result JSON](t75_result.json) pins inputs, code hashes, compiler flags and
software versions. The run exited 0 in 62.21 seconds with four CPU threads;
no GPU, emulator, console or server was used. Outputs, including raw Q6,
logits, hidden vectors, seen sets and binaries, are private at
`/Volumes/NVM/Tensor64-Private/working/b-wza2-t75-20261113-v2/`. The first
attempt failed on the second host step: the new probe mistakenly overwrote the
high token byte, turning token 468 into 54272. The first output still matched
its CRC. A private diagnostic pinpointed the invalid token, the byte write was
fixed, and the successful rerun reproduced both saved anchors. No checkpoint or
bank was changed.

Reproduce with a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/compare_t75.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 240
```

A useful next investigation is to capture corresponding intermediate hidden
vectors in execution order at the first prompt position where they differ,
then separate expected QAT/runtime arithmetic differences from any topology,
routing, or state alignment issue. A longer T75 comparison should retain the
same integer head and seen-history contract, stopping at the first differing
selection before claiming an aligned trajectory.
