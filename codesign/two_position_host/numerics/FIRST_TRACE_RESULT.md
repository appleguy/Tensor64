# b-wza2: first prompt token intermediate trace

On 2026-11-13, a bounded CPU-only run traced position 0 of the same pinned
128-token prompt used in the earlier T75 experiment. Both paths received token
ID 0. The C host used `e_state_reset`, empty KV state and the archived replay's
Engram row lookup; the checkpoint used its ordinary INT4 QAT/q15 full-prompt
forward with no left context. Both initialize position-0 routing from the
learned default route. All ten initial expert IDs matched
`[3,4,5,4,1,6,4,5,2,4]`; their gate values had maximum absolute difference
1.1921e-7. The first attention norm's 512 learned weights, input embedding, and
post-step-embedding attention input were bit-identical. These checks establish
alignment at those boundaries, not equivalence of every state variable.

The first observed floating-point mismatch in execution order occurs in the
first attention RMSNorm output: 502/512 values differ, max absolute error
**1.1920929e-7**, mean **9.6143e-9**. The first unequal element is index 0;
the maximum is at index 44 (C 1.1090232134, QAT 1.1090230942). With a
1e-5 absolute reporting threshold, the first measured boundary exceeding it
is the first **query projection before RoPE**, max **0.0004097521**, mean
**0.0000832918**. The 1e-5 threshold is diagnostic, not an acceptance limit.

| First pass boundary | Max absolute difference | Mean absolute difference |
|---|---:|---:|
| Input embedding | 0 | 0 |
| Attention norm input | 0 | 0 |
| Attention norm output | 1.1921e-7 | 9.6143e-9 |
| Query projection | 0.00040975 | 0.00008329 |
| Key projection | 0.00028658 | 0.00009550 |
| Value projection | 0.00021439 | 0.00006398 |
| Projected attention output | 0.01895665 | 0.00373887 |
| Post-attention residual / FFN norm input | 0.01895666 | 0.00373887 |
| FFN norm output | 0.00736001 | 0.00091851 |
| Shared FFN output | 0.00622845 | 0.00097947 |

The C RMSNorm accumulates squared values sequentially in float and uses
`sqrtf`; the trainer uses PyTorch reduction and `rsqrt`, so a small floating
rounding difference is expected even on identical input and weights. The C
projection dynamically quantizes activations to signed Q13, then performs the
INT4/Q15 integer GEMV with Q6 accumulators and float epilogue; ordinary QAT
uses floating-point linear algebra on fake-quantized weights. RoPE, KV
quantization, attention reductions, and later nonlinearities also differ in
implementation. Those are expected arithmetic differences, not proof of a
fault. This experiment does not isolate their individual causal contributions,
prove the first mismatch inside a boundary, or establish full parity. Position
0 has no prior token, so this is not a test of subsequent cache or route
alignment.

The C source was instrumented only in a new private copy, with fail-closed
single-occurrence source anchors. It captured 20 ordered execution passes and
first-pass Q/K/V/attention outputs. The checkpoint hooks capture the actual
forward results rather than recomputing a different matrix shape. The traced
C run reproduced the earlier two T75 tokens and their logit and Q6 CRCs. An
independent verifier recomputed all 105 vector metrics, thresholds, weights,
route IDs, and C anchors; all 105 C and QAT vector files were also byte-equal
to the prior separately run trace before route/weight instrumentation.

[Trace result JSON](first_trace_result.json) contains all metrics and hashes
of the checkpoint, architecture, export, bank, prompt, source, instrumented
core and build manifest, plus software/compiler versions and flags. The
successful run exited 0 in 66.83 seconds with four CPU threads under a
240-second process-group watchdog. No GPU, emulator, console or server was
used. The checkpoint and bank were read only. Raw vectors, executable and
instrumented source are private at
`/Volumes/NVM/Tensor64-Private/working/b-wza2-trace-first-20261113-v4/`.

Reproduce with a fresh private output directory:

```sh
/opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/trace_first.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY --timeout 240
```

The next discriminating test would feed the *same captured normalized vector*
into each first query projection and compare C activation codes, Q6 integers,
and dequantized output against an independently reconstructed INT4/Q15
reference. A corresponding identical-input RMSNorm control can quantify the
reduction/reciprocal-square-root contribution. That would separate numerical
contract differences from errors without assuming equality.
