# SOL11 turn 7: authorized INT4 contract, design and preregistration

**Owner selection applied:** new INT4 lookup rows and INT4-packed K/V projections with shared fixed-point semantics. The previous INT8/FP32 export mismatch is now a *superseded format*, not a reason to stop.

**Delivered (all outside Git):** `sol11_contract_v1.md` specifies SD row packing, exact v2 hash/table mapping, RSP/CPU ownership, the fused **1024×512** tile layout, gate/residual ordering, scoped **3424-byte DMEM** budget and two falsification probes. `sol11_fusion_pack.py` builds the properly interleaved K/V matrix from two existing 512×512 INT4 packed matrices; its host self-test **PASS** (size 264192 bytes, reversible unpack, nibble and scale indices). `sol11_frozen_predictions_v1.json` and `.sha256` were written **before any SOL11 console observations**, digest `99ac4acab19ef6ac1ef9da05948652258e1ae951f6d1766a8e4599a6142565e2`.

**Frozen point [80% interval]:** compute TOKEN delta vs stand-in **+2.46 [1.21, 5.31] ms** (absolute Engram compute **5.35 [4.10, 8.20] ms**); fused GEMV **119 [96, 136] MMAC/s** whole-call; g3l2 wall change **+1.8 [0.0, 5.2] ms** from 579.1 ms; overlay-owned DMEM **3424 [3424, 3424] B**; host/console full-bit-parity probability **0.90 [0.75, 0.98]**. These are **HYPOTHESIS**, not physical measurements.

**Remaining:** add checkpoint-to-INT4 row/projection exporter, staged-X5/RSP driver integration and independent full-output host C oracle, then run only the owner's permitted checks. No repository file, stage, commit or console was touched.

STATUS: CONTINUE
