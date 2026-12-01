# SCO-340 repair case inventory — HOST / UNCLEAN

The SCO-173 cases were negative controls that deliberately asserted the old mismatch. The list below maps them to required positive assertions; it is not a passing test report. The original runner and its historical source guard remain unchanged.

| Original case | Required positive assertion / current status |
|---|---|
| engram-floor | QAT floor and exporter code generation agree; current exporter has the floor, serialization underflow still must fail explicitly. |
| engram-storage | Zero has a sentinel; nonzero unrepresentable row scales reject; representable FP16 error is explicitly specified and tested against the chosen tolerance. Partial tests only. |
| activation-reciprocal | A source-bound C fixture distinguishes rounded-reciprocal multiplication from division (5581 versus 5580); tie, tail-padding, sum and nonfinite checks passed. An independent scalar implementation also matched 32 synthetic cases. Full graph and target behavior remain open; see `test_activation_v2.py` and `PROGRESS.md`. |
| short-group | Metadata distinguishes logical and padded columns and C reads the same code at every tail coordinate. HOST padded-layout code access passed for all 16 x 128 positions; end-to-end activation padding remains unverified. |
| head-overflow | Fused and materialized head share checked overflow behavior; adversarial overflow rejects. HOST checked C test passes overflow rejection for GEMV and fused head; output token stays invalid. |
| signed-zero | Original weight fixture: HOST QAT and isolated Q0.15 packed decoder both return positive zero for the negative small weight, while the floating control returns negative zero (`test_weight_signed_zero_v2.py`). Normalization is a separate boundary: the checked candidate preserves multiplication-derived signs in optional FP32 output, while integer codes collapse both signs (`test_signed_zero_v2.c`). Neither is a frozen graph-wide rule or target proof. |
| bmm-layout | A proposed ascending-K FP32 multiply/add order for contiguous [expert, output, K] weights matches independent scalar code bit-for-bit in two synthetic host shapes; NumPy backend differs. The original source-bound PyTorch singleton fixture now restores exact output by restoring QAT strides (`test_bmm_layout_repair_v2.py`); graph integration, target semantics and full acceptance remain open. See also `test_linear_order_v2.py`. |
| scale-route | Direct Q0.15 scale and deterministic dynamic selection, with all changed margins recorded; CE graph diagnostic in progress. Does not prove an independent runtime. |
| router-tie | Lowest ID for equal finite logits; HOST top-1 adapter has focused tests; deployment binding and scalar-oracle parity remain unproven. |
| rank-head-tie | An isolated candidate chooses the lowest ID among equal rounded finite FP32 logits in fused and materialized modes. An independent scalar composition matches both projections and intermediate quantization on 12 synthetic host cases. Production integration, target semantics and trained-graph parity remain open; see `PROGRESS.md`. |
| double-round | Direct FP32-to-Q0.15 RNE path is used; negative control keeps the 3276 bridged versus 3277 direct distinction. Focused HOST test passes; production integration remains. |

Full-graph generation requires independent complete packed and RSP-oracle implementations and 20 public prompts; neither is supplied by the diagnostic graph reuse. Do not mark any acceptance item passed merely because a case appears above.
