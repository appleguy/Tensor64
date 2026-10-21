# SOL11: stopped at source-contract mismatch

**Smallest next increment completed:** verified the earlier source-audit report and result JSON exist. The source conflict remains the stopping condition: `export_engram_v2.py` emits **8-bit rows (64 INT8 values + FP16 scale, 66 bytes)** and **FP32** Wk/Wv, while SOL11 specifies **INT4** lookup rows and projections. `EngramV2.forward` fake-quantizes Wk/Wv to INT4 only when `qat=True`. Source locations and details remain in `answer.md`.

Per the explicit **stop-and-report** rule, no RSP code, C oracle, or frozen predictions were invented. The next authorized step requires selecting a deployed INT4 export and exact arithmetic contract or revising the requested precision. Repository and console remain untouched.

STATUS: CONTINUE
