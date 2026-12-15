# Review prompt history

## December 15, 2026 · version 2

Use [version 2](reviewer-v2.md) by default. It asks reviewers of stateful work to trace settings and success conditions through normal runs, tests, fallbacks and restarts. It also asks which other checks protect the result. The conditional paragraph adds 59 words. Skip the extra analysis on a stateless change.

The first review found a checkpoint identity mismatch. A subsequent review of four revised files used this prompt in the same free Savant 1.4 Max session. Savant correctly recognized the first repair and identified an earlier interruption window. A local replay demonstrated that a job at step 4,095 could resume to 4,096, while reaching 4,096 before making the named copy caused the trainer to refuse a second launch. A separate claim applied to a standalone publication helper. The wrapper already compared the source and copy. No scored run was shown to have bad weights.

Keep the [small interruption exercise](examples/README.md) for future reviews. Preserve the original evidence under the Tensor64 workspace in `codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/review/lead-audit/`. The follow-up tested a different revision. It supports keeping the instruction and does not establish a model ranking or a controlled improvement rate.

## December 15, 2026 · version 1

[First common prompt](reviewer-v1.md). Ask for both correctness and simplification. Keep these answers separate so a valid design idea is useful even if the reviewer cannot reproduce a fault.

The motivating example was a training diagnostic that performed a second backward pass. An expert kernel could write gradients directly during measurement. Testing the scalar loss alone could miss that interference. A useful control compares measurements enabled and disabled across multiple microbatches, includes optimizer state and checks that the earlier implementation fails. This was discovered by lead and ML follow-up before the independent review.

The first review uses the R1 distillation trainer. Savant 1.4 Max received the whole approved source path. DeepSeek checks restart state, ERNIE checks gradients and Muse examines the design independently. Preserve findings and corrections in the dated review receipt. Use current availability and the actual task when selecting future reviewers.
