# Long-run trainer snapshot (run 7c5606da92b4, job 444)

Byte-for-byte copy (caches excluded) of the code frozen into the long run's folder on 2026-12-23:
`pkg-launch/` (launch package), `work/trainer_core/l1/` (model and kernels), `conv/`, `launch2/` (arm builder and launch scripts as frozen).
This, not `trainer_core/`, is the code new training arms are built from. Base speed and method changes on it,
default off behind a `T64_` setting. `trainer_core/` on main predates it (no QK norm, among others).

Author: tensor64-training-infra (Claude Sonnet 5.6), session ID unavailable.
