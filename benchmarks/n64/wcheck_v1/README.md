# wcheck_v1: per-pack weight check, production-path pieces

`wcheck_kernel_transform.py` derives the check kernel from the production SOL5 `ScaledGemv_Batch` text (never edits it):
lane-sum signature (v25/v26/v27) + 48 B signature DMA out to the pointer in the previously unused 8th command word.
Design and registered prediction: `docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_design_v1.md`.

For the seven-chunk W7 overlap ROM, the builder can combine `--overlap --wcheck`. Its seven 192-row gate/up command
signatures use separate DMA buffers and are accumulated modulo 2^16 before comparison with the full-matrix directory
signature. The builder still limits this combination to the dense g5l2 F1344 real-Engram build with `--pi-fast`.
This is an Ares functional check; it does not establish physical timing. Example cell builds use `--emu --builds g5l2`
and an optional `--wcheck-inject MODE:STEP:LAYER:MAT:WORD`.

Assembled size (libdragon rsp.mk, 2026-10-24 ~9:25 PM PDT, `size` of the ucode ELF): text 3,776 B (registered band 3,768..3,784 B,
limit 4,096 B), data 4,032 B (registered 4,032 B, unchanged vs the probe's 0xD40 saved state). Production SOL5: text 3,664 B.
Diff of the transform output vs `rsp_lane_sum_probe/rsp_lsum_prodsig.S` is only the default-off `T64_RSP_OPP1` wrapper and the two
inserts (entry: `lw t3, CMD_ADDR(28, 32); sw t3, 36(t4)`; tail: `DMAOutAsync` of 48 B from GV_SIG). GV_PARAM offset 36 is unused by production.
