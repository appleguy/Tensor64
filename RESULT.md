Incomplete: commits c2ba2fee,4417972b,c859f8e3; D256 scratch-ABI build path and exponent-aware Q6 C GEMV only; no complete Monad ROM/build artifact.
Tests: N64 D256 overlay unittest (3 PASS); host test_kernels_host.c compiled with cc -std=c11 -O2 -Wall -Wextra -Werror and all host kernels — PASS, including scale_exp 0..10.
Oracle floor: 28,533,321 B/token; PI-raw floor 1465 ms/token at 19.5 MB/s; exact card-write/sustained-run commands unavailable because no Monad build/assets.
Validation: no Ares smoke, console, SC64, card writes, or 128-token/CRC run; b-oqnlw remains open with no Tick prediction comparison landed.
Next-difficulty: 5.0 implement actual D256 4Q/4KV 64-layer decode, eps/ctx2048 RoPE, tied head and fail-closed SD stream loader; then Ares smoke and exact 128-token oracle parity.
