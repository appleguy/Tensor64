Incomplete: INT4 CPU score completed; clipped export is ready (47 tensors, 803,408 clipped values, 1,505,280 B/token estimate); clipped BPB/decision/Bead/sampler remain unmeasured because local idle CPU fell to 3–10% and the INT3 run stopped at 168/1173 heldout sequences.
Code commit: d6cc5859; tests: py_compile OK, clip_export.py OK, INT4 cond_gap_nll.py CPU run OK; INT3 run interrupted.
Next-difficulty: 3.0 rerun clipped CPU score when a local idle-core window is available, compare review_pack BPB, then decide adoption or QAT Bead.
