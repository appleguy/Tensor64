# Qwen3.8 original 248K full-logit scorer: qualified partial evidence and recovery path

**2026-11-02 read-only forensic, WRX80, HOST / UNCLEAN, train-role teacher scoring only.** No new Qwen inference, GPU, subscription spend, service restart, original-file mutation or GPU reservation. This is not acceptance of the failed full-job output.

## Original checked experiment

Existing WRX80 source location:
`E:\Tensor64\sco301\run_qwen38_full_logit_20261031T1721Z_retry02\`

The original Qwen3.8-27B Q4_K_M source weights, tokenizer, prompts, native 248,320-ID to frozen 16,384-ID mapping, GGUF EOS and full-logit server were SHA-pinned by the previous owner; the supervisor acquired only physical RTX4090 GPU0 in that historical experiment. Its original `SEQUENCE_EXIT.json` SHA256 **`6cf338227d8315628d1211653c4ef08478d26d36fee5628068e875d40ff84d53`** records child exit **1**, sampled peak **15,563 MiB**, expected full summary absent and GPU0 lease released. The child `urllib` failed with **ConnectionResetError [WinError 10054]** while requesting a full 248K-class JSON distribution from the local llama server. The original post-run stderr contains no source-relevant Python `OSError(22)`; that latter error is in a different parent failure disposition, not this child.

**11 source-pinned row checkpoints were saved** before the disconnect. Private original file SHA256 **`d3dbfd594cdab324e4f3b3dffca647f3c6f9acd871b3562291a08a640017a310`**. A new read-only independent host-side forensic analyzed those 11 rows without echoing private text, token IDs or prompt hashes:

- 11/11 flagged `valid_full_probability_row`; each returned **248,320 distinct native output classes**, projected mass and normalized native source mass within tolerance. These are partial internal-validation claims, **not** proof that the overall run succeeded or was representative.
- Mean **explicit residual probability 1.1827e-5**, maximum **2.0993e-5** under the original first-hop mapping and source-special policy. Top-32 projected Ultra mass median **0.99376**, minimum **0.97962**. This is highly concentrated for the selected prompts, not a general teacher score.
- Mean **2.541 seconds/request** for the local full-head JSON request, including reported server prefill and serializing 248K entries; this is **not** measured accepted KD labels/s over a full source panel.
- Original source JSON float sums deviated by at most **0.00037006** before full-vector renormalization; the printed validated rows normalize the complete head. This matters because top-K-only normalization is not an acceptable substitute.
- Server log has 110 lines/12,207 bytes. The forensic finds **zero** matched explicit CUDA OOM, host allocation, fatal, server-shutdown, HTTP failure or slot/context-error log categories. Absence of recognized text in logs is not proof no hidden server failure; the connection reset still occurred.

**Data restriction:** these are optimization/train-role prompt prefixes and are not production KD, clean selection or lockbox results. The parent exit is 1. No Qwen teacher is yet full-logit-qualified on a representative panel, and Q4 fidelity versus a higher precision teacher remains unknown.

## Correct next experiment

- Preserve all original artifacts and wrong-way failure receipts. Do **not** auto-replay the identical full 248K JSON server job or claim these 11 rows were a valid full run.
- Research a bounded, **one transient teacher-scoring job** on physical WRX GPU1 RTX4090 **only after a fresh canonical CAS lease and full hardware/queue/PAUSE/SC64/WHEA/driver/power/thermal preflight**. Never touch GPU0 DeepSeek or GPU2 ownership, never acquire a standing Qwen inference reservation or split across GPUs. No new paid service.
- Require post-model-load ≥6 GiB VRAM free (Qwen prior Q4 sampled ~15.6GiB, so appears feasible on 24GiB but must be remeasured). Disable MTP speculation and use source-native EOS/turn-end handling.
- Change the controller contract first: bounded per-row server lifetime (e.g., ≤8 valid row requests then restart server inside the **same admitted single-GPU sequence**), exact checkpoint-readback and source row hashes, unaccepted partial results on any error, explicit JSON response byte caps/timeout, and complete native 248,320-ID probability mass before 16K projection. New code/version/negative CPU tests required; not a blind retry.
- Evaluate a **small predeclared equal-input Qwen-vs-LFM teacher-quality panel** separately from full-head numerical acceptability; answer exactness, short reasoning content, explicit EOS, total source/reference latency, accepted labels/sec and full mass. Original source roles must be research/scoring authorized and source-family metadata retained.
- Qwen3.6 and Groot share ordinary BPE with Qwen3.8; repeat **model** tests when warranted, not tokenizer geometry experiments. Qwen3.8 full specials differ (native GGUF EOS248046 vs official text EOS248044); verify answer end separately from document end.
- Reconcile with Lead's existing SCO-396 queue, source permissions and the exhausted Codex weekly allowance; use subscription-backed, approved Claude Lead session rather than retrying failed Codex providers. Do not run a second owner.

Reproduce the **read-only, aggregate-only** forensic: `E:\z-build\venv-teacher-bakeoff\Scripts\python.exe E:\Tensor64\sco301\qwen38_partial_logit_forensic_20261102.py` or the committed `forensic.py` from this directory. The script does not modify original scored rows, server logs or benchmark checkpoint. Preserve source and result at least through November 30, 2026.

**Bottom line:** Qwen3.8 has a working single-GPU answer-generation route and a promising **11-row partial** complete-vocabulary probability projection; **reliable Q4 full-head soft-label collection is still unqualified**. LFM2.5-8B remains the more mature operational soft-label teacher; Qwen3.8 is the highest-value next model to qualify for independently measured answer quality.
