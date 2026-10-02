# SmolLM2-135M-Instruct g64 INT4, end-to-end 100-token Ares run (archived)

Branch `smol-e2e-decoder`, build `MODEL_SMOL_DECODER=1 SMOL_MAX_NEW=100 SMOL_PROMPT=1`, pack T64SMF03
(cloud re-quantized g64 checkpoint, not the bit-identical pinned Mac file). Ares (build `0aafd85`)
under Xvfb in the cloud VM, ExpansionPak on, default PI timing. Log came out through the SRAM save file
(`cloud-ares-smollm2-g64-100tok-gravity-sram.log`, every 10th step recorded). All times are Ares guest
counters at 46.875 MHz; host wall time for the run was 1779 s (emulator ran ~0.65x real time).

Prompt "What is gravity?" (34 tokens after chat template), 100 generated tokens, greedy.

| Item | Guest time |
|---|---|
| Prefill, 34 tokens, layer-major batched | ~108.9 s (3.2 s/prompt token). The log's total_ticks is wrong: the 64-bit extension missed a 32-bit wrap; reconstructed from the component sums. |
| Decode step, early (ctx ~35) | 14.56 s/token (682.7M ticks): PI wait 10.4 s, RSP 1.57 s, CPU epilogue 1.73 s, head 3.1 s of the step |
| Decode step, late (ctx ~135) | 14.97 s/token; attention grows 0.37 s -> 1.37 s |
| Streamed per token | 75.6 MB; PI-bound (streaming of the next slab overlaps compute) |
| RDRAM heap used | 6.58 MB of 8 MiB |

Generated text (100 tokens):

> Gravity is a fundamental force that governs the behavior of the universe. It is the attractive force that keeps the planets in orbit around the sun, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole, the universe as a whole

The output is coherent for the first sentence and then falls into greedy repetition, as the
24-token native/MLX sanity runs predicted. Earlier baseline (before optimization) was 33.4 s/token.
