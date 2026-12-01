# W8 Lead review

Scope: HOST source, linked receipts and analytic cost; no N64 execution. Lane C, b-v2qma (Pebble-25M token latency at accepted fidelity). Source: /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-w8-g64-safe-20261121/RESULT.md and adjacent files.

Findings sent Agent Mail 15719 to web-t64-codesign (delivery to thread not yet verified; previous mail 15540 had no Web binding):
1. `rsp_w8x64_24_doublebank.S:48-52,70-85,147-149`: a3=0 underflows tile count after entering the loop; original 16-row source also lacks zero/misaligned guard. Require positive validated count or safe no-op and test boundaries.
2. `w8_tick_24.py:131-136`, `W8_24_TICK_COST_IR.json:59-63`: 0.704 us is a serialized fully exposed PI penalty divided by saved submissions, not a universal lower bound when PI and SP/compute overlap. Label assumptions and model exposure/critical path.
3. `export_w8_rsp_tiles.py:67-68,118`: FP16 scales stored little-endian in host fixture; N64 is big-endian. Target ABI must explicitly convert or export big-endian and verify target decode. Host byte matching alone is insufficient.

Four selected read-only tests passed: full-range bound, independent scalar/vector groups across widths, K608/R2707 padding, sign and dequantization. Arithmetic: 66052*127*256=2147482624 <= 2147483647, conditional on W8 values in [-127,127] and the stated source arithmetic. Earlier recorded 16 tests and source hash matching were not independently rerun (no-rehash). Export source asserts original GPTQ code and FP16 scale receipts; 16/24 fixture tests compare source hashes but do not prove silicon semantics. Section receipts show 24-row 3840-byte DMEM, 1024-byte IMEM, source textual op equality only; hardware behavior and runtime allocator remain unverified.

Suggested admitted physical A/B after fixes: same real-weight and activation groups, compare 16-row and 24-row double-bank over representative K608 tail and K2432, checking every output against integer oracle, measuring PI/SP overlap and end-to-end elapsed time with equal workload and pinning; include 32-row as subsequent arm if the owner of SC64 admits it. No physical claim or run here.

Guidance was sent the live path `/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/terra-lead/AGENTS.md`; message 15715 says t64 digit regex now accepts the class. Candidate guidance remains staged, not adopted.
