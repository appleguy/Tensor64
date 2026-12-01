The two initial Tensor64Web results are reconciled, and I added source-backed comments to **b-v2qma (Pebble-25M token latency)** and **b-7bk.16.1 (SC64 profiler gateware)** without changing their status.

- **W8:** The reported 13 tests are host tests. The full-model KL of 0.000587180 bits and 47/48 top-1 result are inherited from an earlier host run; the strict `1e-6` surrogate remains unmet. The 16-versus-24 costs are modeled, not physical timings.
- **Gateware:** The target is MachXO2. Area, timing and discrimination remain open: both historical images pass the synthetic SDF fixture. Flash and hardware testing remain deferred.
- **Guidance:** The candidate fixes Tensor64Web routing, but it no longer matches the current generated build, which adds a research-lookup instruction. I placed the pair on **HOLD** and asked Guidance to restage it; I did not request installation.

The two same-thread follow-ups are staged with the existing runner; I did not duplicate them or verify new send receipts. My next direct task is a source-only comparison of the existing physical ROM review’s 16/24 inputs, queue ABI and checksums against the W8 128-token probe index and A/B plan. That complements the Web follow-ups without building a second harness.

I saved the [reconciliation receipt](/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/WEB-RECONCILIATION.md) and updated the [continuation cursor](/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/CURSOR.md). No physical W8 run was claimed or performed.