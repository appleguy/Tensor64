# W8 fix review

Verdict: three prior findings corrected in host source and receipts; hold physical correctness/performance and deployment claims until target execution. Source root: /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-w8-g64-safe-20261121.

- Guards: rsp_w8x64_16_checked.S:47-55, rsp_w8x64_24_doublebank.S:52-57 and rsp_w8x64_32_singlebank.S:53-61 reject invalid counts before DMA. Actual linked-opcode prologue interpreter tests cover delay slots and valid/invalid values, including 25M shapes; passed locally. No RSP execution.
- Scale ABI: export_w8_n64_be.py:65-83 swaps each little-endian halfword and checks independent IEEE conversion against NumPy; target archive receipt lists f20411a8 (16) and a08977f3 (24). Boundary conversion test passed locally. Full-scale conversion and archive digest are prior lane receipts, not independently rehashed or rerun; target MIPS conversion remains unimplemented/unverified.
- Cost: w8_tick_24.py:131-150 distinguishes exposed serialized, hidden PI, and hidden setup scenarios. Focused scenario test passed. Neither exposure nor timing is physically measured.
- Four test_w8_review_fixes cases (guard, 25M geometry, halfword boundaries, crossover) passed with python3 -B and bytecode disabled. Full suite 21/21 is lane-reported, not independently rerun; its full-archive test rehashes trusted data, contrary to no-rehash.
- Quality remains held: W8 GPTQ 25M fails 1e-6 host surrogate; quality acceptance for 25M undefined. No physical timing or target parity established.
- Bead b-v2qma received next-priority comment: future admitted 16/24 double-bank comparison, K608 tail and K2432, actual weights, integer oracle, matched pinning, end-to-end and PI/SP overlap; 32-row later. No status or resource change.
- Guidance candidate contains live Lead prefix and former t64 build, but current build e1dcdc adds protected local-benchmarking rule absent from staged c59bfad. Asked Guidance to refresh; stale candidate held, no land request yet. Existing proposed hash is prior receipt, not rehashed.
- Thread identity matches original per environment; mobile pairing remains unverified. Old Studio lead left asleep.
