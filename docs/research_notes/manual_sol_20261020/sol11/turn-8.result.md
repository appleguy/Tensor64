# SOL11 turn 8: verified row-address/encoding draft

**Review of turn 7:** The fusion packer's self-test did *not* validate actual Engram-v2 token hashing, SD table addressing, or row encoding. The wording could be read as implying a ready exporter or bit-exact target implementation; neither exists yet. The frozen performance intervals remain subjective **HYPOTHESIS** and cannot be regarded as validated by the two host packer tests.

**Smallest new increment:** Added task-local `sol11_row_contract.py` (draft, no repo changes). It implements seed-zero v2 order-2/order-3 four-head hash, correct absent-context sentinel 8192, 8 table-specific sector addresses, and 128-byte INT4 row slots (32 nibble bytes, BE FP16 scale, 94 zero-padding bytes). The standalone host check **PASS** for two pinned eight-row hash vectors, all table address boundaries, zero row, and nonzero quantize/decode. Verified the eight C hash-multiplier arrays agree with `engram_v2.py`'s SplitMix generator. All tables consume **262,164** 512-byte sectors at LBAs **8192..270355**. Re-ran fusion packer self-test: **PASS**.

**Still open:** checkpoint-to-INT4 exporter and its quantization-quality check; staged decoder/SD integration; independent C full-forward oracle; console compilation and physical measurements. Original frozen manifest was not changed (SHA-256 `99ac4acab19ef6ac1ef9da05948652258e1ae951f6d1766a8e4599a6142565e2`). No repository edits, staging, commits, or console operations.

STATUS: CONTINUE
