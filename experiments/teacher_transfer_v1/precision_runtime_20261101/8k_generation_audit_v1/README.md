# Tensor64 8K vs 16K full 20-prompt text audit

**Purpose (2026-11-01):** Compare the existing, independently admitted RTX3090 8K CDB3-MoE generation baseline with the original 16K CE and KD 20-prompt outputs. This work is CPU-only; it creates no model, GPU lease, new inference job, raw-text export, or student-training permission.

## Source roots and ownership

Original owner: Tensor64 Training, issue [SCO-339](https://Scotts-Mac-Pro.local/SCO/issues/SCO-339). Coordination: [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396). At 17:00 PST, a read-only GPU2 check found Training already running **the exact same** 8K generation, and this operator intentionally did **not** dispatch a duplicate. Original parent PID 148268, child 150460, canonical GPU2 lease holder `SCO-339-8K-TEXT-CONTROL-GPU2-20261102-V1-01`.

The original, already-running GPU2 experiment uses 20 public-safe prompts, **both greedy and temperature-0.7 conditions** (40 total outputs), original step-22,888 8K final checkpoint and unique tokenizer. It is a better complete source than a separate greedy-only operator draft; the draft was retired without launch. Original private run:

`E:\Tensor64\sco339_eval_20261101\GPU2_8K_TEXT_CONTROL_V1_20261102_01`

Inputs and pins:

- 8K checkpoint `T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\final.pt`: SHA256 `5855afc10d727a616fadc18485b389666ac29bb51ff8e1eb8e622c4c587aff83`, size 3,715,763,892 bytes.
- 8K tokenizer: SHA256 `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`, vocab8192, EOS0, context512.
- Original public-safe prompt panel SHA256 `807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412`.
- 16K CE file SHA256 `395b2b996340a3abc69a906c7cec76c6b9318d82aaf3def852bb7652b4b82733`.
- 16K KD file SHA256 `3acb46c82eb2c743dfd3f04a085c7b10982fc79055809b3d9607c8c86bcd12c6`.
- Existing 8K trained exposure 2,999,975,936 positions, versus 200,015,872 for **each** 16K CE and KD arm. **A difference cannot be attributed to tokenizer size, architecture or KD by itself.**

## Execution, only after original GPU2 supervisor completes

Use the versioned source-pinned `audit.py` (4/4 synthetic/failure-mode tests passing) **after verifying** the original `EXIT.json`, 40-result `8K_20PROMPT_TEXT.json`, and released lease. It fails closed on missing/partial/duplicate prompt rows, source hashes, mismatched seeds, EOS, checkpoint/tokenizer IDs, or output/lease receipts.

On WRX PowerShell (CPU-only):

```powershell
$b = 'E:\Tensor64\sco339_eval_20261101'
$r = "$b\GPU2_8K_TEXT_CONTROL_V1_20261102_01"
$analysis = "$b\8K_GENERATION_AUDIT_20261101"
& 'C:\Users\Tech\AppData\Local\Programs\Python\Python312\python.exe' "$analysis\audit.py" `
  --ce "$b\GPU1_STAGEA_V1_20261101_01\CE_20PROMPT_TEXT.json" `
  --kd "$b\GPU2_KD_GENERATION_V2_20261102_01\KD_20PROMPT_TEXT.json" `
  --base8k "$r\8K_20PROMPT_TEXT.json" --exit "$r\EXIT.json" `
  --panel "$b\UNCLEAN_prompt_rubric_v1.json" `
  --output "$analysis\8K_CE_KD_AGGREGATE_V1.json"
```

Output contains only aggregate EOS counts, generated-token lengths, 4-gram repetition, and paired binary changes for the identical 20 public-safe prompts; **no raw prompt text, per-prompt sequence IDs, or generated text**. It uses the original severe-repetition threshold of 0.5 repeated 4-gram windows, not a new metric. Any coherent-response rubric remains single-reader, not independently certified. All source findings remain **HOST / UNCLEAN** (178 legacy train/4 validation, 297 lexical train/2 selection, semantic/near-duplicate/source-family/all-turn audits incomplete); do not train from evaluation panels.

Retain the original source/exit/model evidence through at least **2026-11-30**. Don't discard a valid GPU2 result just because separate abandoned source variants exist.

## Safety notes

GPU1 J4 matched CE/KD training was already running under its own 4090 lease; do not mix physical devices within a matched pair. GPU0 DeepSeek is preserved. No teacher quantization change, model splitting, paid inference, or live model-process restart is part of this CPU analysis. Keep the source in Tensor64 and the private aggregate on WRX. Never re-launch the already-running 8K job as part of this audit.

## Original 16K EOS target exposure, CPU-only verified

A separate read-only audit of the original, SHA-pinned SCO-165 **train-role** replay (`x.npy` SHA `ce4d5c81...`, `y.npy` SHA `27272cfa...`) found **205,855 EOS ID 0 targets among 200,015,872 targets (0.102919%)**, and zero PAD ID 1 targets. The exact J4 6,096-microbatch/381-update candidate contains **51,350 EOS targets of 49,938,432 positions (0.102827%)**, with **zero updates lacking an EOS target** and 109 to 169 EOS targets per update (median 134).

This **rules out the literal claim that the 16K model never receives EOS supervision**. It does not demonstrate that the model learns *conversational stop behavior*: the training-role EOS may be corpus/document separators, and the small EOS-target fraction plus raw-prompt/no-chat-template generation could contribute to poor stop rates. The original 8K model's EOS training distribution was **not** measured by this check. Separate hypothesis tests are required before blaming the tokenizer, model architecture, or training objective.

The original private audit receipt `E:\Tensor64\sco339_eval_20261101\8K_GENERATION_AUDIT_20261101\EOS_TARGET_FREQ_V1.json` is SHA256 `623956a9eb0202b1cac5c7e7c1c918a7860279afcfd36f19b51248835cf8a64e`. The CPU-only source is `audit_eos.py` with three additional small-fixture regressions. The CPU tool read the original frozen token arrays solely to count EOS/PAD. It did not read model weights or prompt text, use a GPU, or emit or persist individual source token rows.
