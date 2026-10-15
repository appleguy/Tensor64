# Experimental standalone RSP quantizer

`sol5_quant.h` exposes the existing Q31 scale metadata ABI and GEMV codes in
[-8191,8191], with signed32 sums per 64 columns. The command consumes FP32
directly, validates the entire input, then makes a second streamed pass. The
CPU materializes one scale; every element conversion and quotient runs on RSP.

`q24_standalone_v1` aligns binary32 significands to the vector's maximum
exponent with nearest-even rounding, retains 24 bits, and computes the exact
nearest-even rational quotient `8191*n/d`. Thirteen restoring steps produce
the quotient for `8192*n/d`; subtracting n from its remainder and correcting
once gives the quotient for 8191. The portable oracle uses uint64 division.
Scale uses the exact normalized ratio d/8191 and a Q31 mantissa. When the
1e-8 scale floor dominates, the RSP instead reproduces the legacy FP32
reciprocal/multiply rounding with an integer 24x24 product.

This is a changed numerical contract. HOST-CHECK: 560 stress cases and
1,000,000 quotient pairs pass. Five trained full-context fixtures pass the
independent CPU oracle: 15,360 quantizer calls, maximum added restored-vector
relative L1 0.00399%, against the unchanged 0.6% gate. A one-code difference
at adversarial half-code thresholds can aggregate to 2.271% relative L1;
the trained-fixture bound is empirical, not a universal guarantee. Lower
14/15-bit intermediates were rejected by that trained gate and are not used.

Native build7 links at 2,224 bytes text, 552 bytes data and 792 bytes BSS.
Its startup target canaries pass for n=128..4096, tiny/zero vectors, sums,
scale and guards. Full decoder physical acceptance is established at 574.394 ms/token, with
quantization at 70.796 ms/token, slower than CPU. The integrated direct-activation
candidate also passes its complete changed-contract oracle. Detailed source
and measurement provenance are in the SOL5 research note. No default promotion.
