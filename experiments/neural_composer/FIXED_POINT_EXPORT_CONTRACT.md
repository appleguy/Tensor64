# Neural Composer fixed-point export contract

This contract targets the private 95,124-parameter event-GRU64 checkpoint. It
defines **integer functional behavior** for host and N64 comparisons; it does
not claim physical N64 timing, audio quality, real-time feasibility, or music
redistribution rights.

## Frozen binary format

`T64NCF1\0` is followed by a big-endian 32-bit JSON-header length, canonical
UTF-8 JSON, then the concatenated tensor payload. The header carries the schema,
source-checkpoint SHA-256, model geometry, arithmetic contract, and a tensor
record table. Each record has a name, dtype, shape, payload offset, and byte
length. `i8` is signed one-byte data; `i16be`, `u16be`, and `i32be` use the
named big-endian representation. The export receipt pins the SHA-256 of the
whole binary. Parsers reject bad magic, duplicate names, invalid extents, and
shape/byte-length mismatches.

## Model and integer arithmetic

- Four voices are ordered P1, P2, TR, NO. Each input concatenates that voice's
  16-dimensional pitch embedding and 4-dimensional run-length embedding.
- The two GRU layers each have width 64. The PyTorch gate order is retained as
  reset, update, new. `bias_ih` and `bias_hh` remain separate and are applied
  on their original sides of the candidate equation.
- Embedding values use one shared power-of-two exponent. Each matrix output
  row uses symmetric signed INT8 weights and its own signed exponent:
  `real_weight = int8_weight * 2**row_exponent`. Quantization rounds to nearest,
  with half cases away from zero. Embeddings clamp to [-127, 127].
- Hidden state is signed Q7. GRU preactivations and output logits are signed
  Q12. Biases are signed Q12 INT32.
- Dot products accumulate exactly in signed INT32. Conversion to Q12 applies
  the row exponent and input exponent, rounding right shifts to nearest with
  half cases away from zero; converted preactivations saturate to signed INT32.
- Sigmoid and tanh use 1,025-entry tables sampled over [-8, +8] at 1/64 steps.
  Q12 inputs are clamped to that domain and linearly interpolated with integer
  arithmetic. Sigmoid returns unsigned Q15 [0, 32768]. Tanh returns signed Q15
  and is rounded to signed Q7, clamped to [-128, 127]. The GRU update combines
  Q15 gates with Q7 hidden values and rounds back to Q7.
- At each sequence boundary, both 64-byte recurrent states start at zero.
  Run-length indices use the existing `neural_events.run_features` rule and
  range from 1 through 24 for ordinary input rows.

## Acceptance tolerance

The host integer reference is compared with the frozen float checkpoint on a
fixed, held-out validation sample. The tolerance is absolute NLL difference at
most 0.01 nats per note, maximum absolute change-logit error at most 0.10, and
maximum absolute pitch-logit error at most 0.10. The dated private receipt
records the checkpoint, dataset and window hashes, sample count, exact metrics,
and rights status. The Ares guest must match the host integer reference exactly
for every recorded hidden-state byte and Q12 output logit.

Checkpoint exports, generated C model tables, validation inputs and Ares
captures derived from NES-MDB remain in `/Volumes/NVM/Tensor64-Private`; none
belongs in Git. The current private training manifest says
`research-only-unverified`. The repo's software license grants no rights to the
underlying compositions, and this experiment makes no rights claim.
