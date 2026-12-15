# Review prompt history

## December 15, 2026 · version 1

[First common prompt](reviewer-v1.md). Ask for both correctness and simplification. Keep these answers separate so a valid design idea is useful even if the reviewer cannot reproduce a fault.

The motivating example was a training diagnostic that performed a second backward pass. An expert kernel could write gradients directly during measurement. Testing the scalar loss alone could miss that interference. A useful control compares measurements enabled and disabled across multiple microbatches, includes optimizer state and checks that the earlier implementation fails. This was discovered by lead and ML follow-up before the independent review.

The first review uses the R1 distillation trainer. Savant 1.4 Max received the whole approved source path. DeepSeek checks restart state, ERNIE checks gradients and Muse examines the design independently. Preserve findings and corrections in the dated review receipt. Use current availability and the actual task when selecting future reviewers.
