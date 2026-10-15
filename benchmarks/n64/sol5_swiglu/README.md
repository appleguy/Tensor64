# SOL5 prepared-input RSP SwiGLU

The fixed contract is `prepared_q14_bf32_v2`. CPU preparation validates FP32
inputs and converts gates to Q8.8 and gate/up vectors to Q14 block-floating
values. The RSP interpolates a 257-entry block-floating sigmoid table and
computes the full signed product before a single arithmetic shift:

```
D = gate_q14 * up_q14
P = D * sigmoid_mantissa_q15
mantissa_q28 = floor(P / 32768)
exponent2 = gate_exp2 + up_exp2 + sigmoid_exp2 - 28
output = float(mantissa_q28) * 2^exponent2
```

The signed 32-bit mantissa preserves low product bits that the original two
VMULF prototype discarded. Its initial trained-decoder fixture failed the
unchanged local relative-L1 gate of 0.006; that failed artifact is retained.
The C reference specifies the exact integer contract. Hardware parity requires
matching both output words and exponents, then the complete decoder oracle.

Gates must lie in [-16,16]. Maximum unbiased FP32 exponents must lie in
[-12,4] for gates and [-12,14] for up values. Zero vectors are supported;
NaN/Inf, subnormals and unsupported ranges reject before preparation writes.
Rounded Q14 endpoints +/-16384 are accepted. Sigmoid exponents lie in [-23,1],
and output exponents in [-73,-7]. The wrapper accepts lengths 1024, 2048 and
4096, 16-byte-aligned buffers, and transfers 64 values per chunk.

CPU input conversion, metadata, cache maintenance, dispatch and FP32 output
reconstruction remain inside the decoder's activation timer. This is not yet
a fully fused RSP activation/quantization path. The decoder canary checks three
lengths and uncached-visible tail guards. The exact changed-contract logit
oracle is bound into the ROM identity; it is distinct from the original SOL4
FP32 logit oracle. Host checks do not establish target correctness or speed.

`make host-test` checks bounded stress vectors, transactional rejection and
exponent endpoints. `make native` builds an AUX-polling link probe, which does
not execute this kernel. Use the full-context decoder variant for physical
parity and timing.
