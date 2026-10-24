# Q16 exact-once scoring packet

The frozen plan JSON remains in the private task input directory and is not copied into Git. Its SHA256 is `c1256290e89cad8c88856d6fce9741562482bbcafbcc08aff7395863357e233a` (`/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-092915-3251/q16_exact_once_plan.json`).

The copied scorer and verdict scripts retain their supplied logic. The checkpoint adapter accepts trainer-format `t64cs_hybrid` checkpoints, scores exact-once windows on CPU, and has scalar and right-padded batched modes. Its CLI enforces the frozen compact trunk: 16,384 vocabulary, d512, 8 query heads / 2 KV heads, 64 head dimension, 256 context, five physical layers, one loop, shared FFN 1,536, and no MoE or Engram.

The adapter parity test requires a committed tiny trainer-format checkpoint with its pinned SHA256 and a measured CPU float32 tolerance. Those values are not yet sealed because the available CPython 3.15 runtime has no PyTorch, and the task forbids network access. The offline package cache has no Torch wheel for CPython 3.15. The eight copied Q16 packet tests pass under the available `python3`; all new Python files pass `py_compile`.

## Sealed fixture and measured tolerance (2026-10-24 13:2x PDT)

CPython 3.15.0 + torch 2.16.0.dev20261022 is now the default `python3`. `q16_tiny_sealed_checkpoint.pt` (vocab 64, d_model 64, 2 layers; written by `make_q16_tiny_sealed_checkpoint.py`, seed 20261024) has SHA256 `6f405422128f7c6ed67ef105cfaf3cf83d5c3b7a33e3e660a04a4a5dce85bc36`, pinned in the test. Measured CPU float32, 1 thread, 64 varied windows (scalar vs batched, batch 7): max_abs = 0, max_rel = 0. Frozen tolerance = the 1e-5 floor (10x measured would be 0). Both tests pass (2) plus the packet suite (8).
