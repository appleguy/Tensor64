# Task for wrx-lead: teacher fit check + scoring-only run (owner-approved 2026-10-25, ledger "OWNER SELECTOR, GPU TEACHER SCORING")
Owner's words (selector): "Yes, scoring only: wrx-lead measures one-card fit for the five contenders, then scores the 2,998 staged documents. No distillation, no cache build, no cloud spend." Contenders: Qwen3.5-35B-A3B-Base, Nemotron-3.5-Lightning-30B-A3B-Base, Gemma 4 26B-A4B (unsuffixed base repo), LFM2.5-8B-A1B-Base, OLMo-Hybrid-7B, plus LFM2.5-24B-A2B-Base.
Priority: after the N3B rescoring and any queued S3 slot; never preempt N3B. Use a 4090 as it frees (dense card ~01:30 PDT 10-25).
1. Fit (per model, best quant that leaves >= 1.5 GiB free): measured peak VRAM, no host offload, 8K context, full-logit path; record rc, quant file sha, runtime (llama.cpp CUDA build or HF). Not fitting / runtime missing => write "runtime-infeasible" with the error, do not skip silently.
2. Provenance before scoring: Gemma: source repo + sha of the GGUF (base vs -it); Nemotron snapshot 434456c9; LFM revs 9156f24f (24B), 8B rev from Hub.
3. Score: bits per byte per document on /Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean (499) and stageB_final (2,499) (docs.jsonl + manifest.jsonl; pull from the Mac; verify manifest sha256 files), one JSON receipt per document {doc id, domain, bytes, nll, model, quant sha}. Same windowing for every model; score by original UTF-8 bytes.
4. Mail t64-training the receipt paths + per-model tok/s and peak VRAM. No KD, no cache, no cloud. Receipt to me by peer mail is authorized.

**HOLD (00:4x PDT):** stageB_final is being rebuilt by t64-data (stale wiki top-up). Do fit checks and the stageA_clean (499) scoring now; do NOT pull or score stageB_final until I mail the new manifest sha256.

**HOLD LIFTED (00:5x PDT):** stageB_final rebuilt; use manifest.jsonl sha256 a581a07727bd7e3c3dcc57b00cc2bb4b1f926fdac232416f98ca25c953c4f37d and docs.jsonl sha256 ebfc705b8b6658fec81f2ea2fefca2810e41d4389aed3c957e63569ba730b461 (2,499 rows). Verify before scoring; any other stageB_final copy is stale.

**HOLD AGAIN (00:5x PDT):** the a581a077 / ebfc705b stageB_final is PROVISIONAL (t64-data still adding pages). Fit checks and stageA_clean only; wait for my mail with a FINAL sha.

**PATH/HASH FIX:** the 499-document clean Stage A set is /Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean/ (docs.jsonl, manifest.jsonl, dropped_ids.txt). It has no manifest.sha256; verify against: manifest.jsonl 8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee, docs.jsonl f1d3e7f44ba935f26562b3f83ed1824c9f97ab534f5acad0f024226d23296e94 (499 rows; I re-hashed them myself).
