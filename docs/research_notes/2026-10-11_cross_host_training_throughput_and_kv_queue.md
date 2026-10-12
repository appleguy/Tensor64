# Tensor64 / Ultra: cross-host training throughput and next matched pilots

Research checkpoint: October 11, 2026. Both hosts were reached directly using authorized Desktop Commander (Mac Pro / WRX80). All observations are read-only. No existing training, inference or LTO tape process was paused, reconfigured, replaced or launched.

## Bottom line

Both systems demonstrate useful, sustained training throughput. Mac Pro has **no currently running T64-CS training** but completed two matched-budget 50,000-step/409.6M-token studies. WRX80 **is currently training** a different sparse MoE model on RTX 4090. Do **not** rank the hosts using their raw token rates without architecture and QAT matching.

### Mac Pro M2 Ultra, two completed experiments

| Run | Finished cumulative average (tokens/sec) | Pre-QAT inclusive from log | Post-QAT inclusive from log | Completion |
| --- | ---: | ---: | ---: | --- |
| Dense 5-layer, 18.3M parameters | 72,660 | 75,653 | 60,916 | 50,000/50,000 |
| 4 physical layers × 3 loops, recurrent-only, 15.5M parameters | 34,511 | 36,127 | 28,524 | 50,000/50,000 |

Raw source: `/Volumes/NVM/Tensor64-Private/working/t64q1/runs/{dense5l_busmatched_50k_nr_mps_20261011,t64cs_ablate_recurrent_only_50k_nr_mps_20261011}/progress.jsonl` and `run_meta.json`, each SHA-256 pinned in `2026-10-11_mac_training_speed_phase_audit.json`.

Pre/post phase data are **inclusive**, not isolated kernel timings: wall-clock intervals include validation, checkpoint serialization and persona evaluation. The throughput logger's cumulative `tok_s` is not the instantaneous current rate. QAT began around step 37,500 on these 50k runs, and later inclusive throughput is about 20%–21% lower than early phase; this includes phase-varying evaluation costs and is not yet an isolated causal QAT kernel measurement.

Mac Pro had ~49% system memory free by `memory_pressure -Q`, 3.1 TiB of NVM free, and no visible T64-CS training process. Agent/inference-related services remain running and must not be interrupted.

### WRX80 Threadripper Pro 5955WX + RTX 4090, active MoE run

Training command: `experiments/t64_quality/train_t64cs.py` with `--arch {"use_engram":false}`, 4 physical layers × 3 loops, **32 fine-grained experts with Top-2 routing and MoE enabled**, not matched to either Mac Pro dense/recurrent run.

Native Windows run directory:
`T:\z-scratch\t64q1\runs\t64cs_ablate_noengram_50k_nr_20261011`

Observed at Oct 11 17:15–17:16 Pacific:
- Step **42,600 to 42,900 / 50,000**, current cumulative approximately **56,700 training tokens/sec** at 32 × 256 × grad accum 1. At 42,600, 348,979,200 training tokens seen.
- Early/pre-QAT calendar rates ~58,200–60,900 tokens/sec, late steady QAT roughly **51,200 tokens/sec**; a short 38k–41k window was 38,460 tokens/sec, influenced by QAT, validation and checkpoint activity.
- NVIDIA RTX 4090 **70–73% GPU utilization**, ~18,068 MiB of 24,564 MiB reported in use, ~161–163 W, ~34–35°C. No thermal concern seen from this snapshot; 70–73% does not prove complete GPU saturation.
- Latest live validation observed at step 42,000: FineWeb NLL 3.7376, TinyStories 1.7398, instruction 2.7394. These are **different architecture** results and not fair Mac comparisons.
- Windows process 9760 (`t64q1-venv`) is lightweight; process 32424 (Python in text-generation-webui environment) holds the worker state/compute. Do not kill either or misclassify them as two independent training runs.
- Approx ~18 GiB total VRAM use versus PyTorch's reported 6.69 GB allocation peak cannot be attributed exclusively to this model without additional diagnostics; do not invent ownership.

## Action taken

1. Added deterministic **read-only** `experiments/t64_quality/training_speed_audit.py`, which validates monotonic source logs, token accounting and timestamp intervals, compares phase-inclusive rates, isolates a checkpoint-free 100-step proxy, distinguishes target token metrics from generated tokens/sec, SHA-256 pins source logs and model metadata, and emits create-only audit outputs.
2. Created `docs/research_notes/2026-10-11_mac_training_speed_phase_audit.json` from both finished Mac Pro runs.
3. Added **non-executing** matched A1/A2 queue generation `experiments/t64_quality/prepare_matched_kv_runs.py`, verifying the recurrent baseline is complete, checking data/tokenizer/reference synthetic-persona sources, and hashing immutable input bytes and final checkpoint. New output directories must not exist before a scheduler launches.
4. Created `docs/research_notes/2026-10-11_matched_kv_train_queue_v1.json`. Two pilots, **81,920,000 training tokens per arm** (10,000 steps × batch32 × seq256): A1 4×3 with unshared KV; A2 identical except `kv_share_loops=true`. Both disable MoE/Engram and use 1408 shared FFN, exact reference persona bin and 8,192-vocabulary tokenizer. **Neither has started**.
5. Ten focused CPU-only regression tests pass. No training SFT promotion, source bytes committed, model checkpoints modified, host resources reconfigured or production tapes accessed.

## Declared public dataset licensing caveat

The reused tokenized training corpus derives from FineWeb-Edu, TinyStories and Alpaca-cleaned plus the separate existing synthetic retro persona bin. The respective HF dataset cards declare ODC-BY v1.0/CommonCrawl terms, CDLA-Sharing-1.0, and CC-BY-4.0. These declarations permit a traceable first-pass research classification, but are **not proof** that every raw web document is independently copyright-cleared or that original source provenance, PII scanning, exact publisher revisions and attribution are complete. The new matched training queue is deliberately **not running** pending an explicit prelaunch source-rights and scheduling gate; do not mix in retro magazine scans or unapproved Ultra SFT.

References:
- FineWeb-Edu https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- TinyStories https://huggingface.co/datasets/roneneldan/TinyStories
- Alpaca-cleaned https://huggingface.co/datasets/yahma/alpaca-cleaned

## Next priorities (one-word Next continuation)

1. When WRX80's current MoE run completes, capture its final progress, checkpoint hash, held-out scores and end-to-end elapsed time. Do not assume success from step progress.
2. Instrument a lightweight native Windows **post-run** GPU profile with small batch/shape sweeps under a brand-new output directory. Investigate ~73% GPU occupancy / 161 W and QAT step cost; do not profile or modify the active 50k job.
3. Run a prelaunch source-rights check and verify Mac Pro GPU availability; materialize two unique A1/A2 10k run directories by copying the **already pinned** original train_persona.bin, not regenerating it.
4. Execute bounded Mac Pro canaries, then sequential 10k matched runs only after resource and data gates pass. Record actual tokens/sec, startup overhead, QAT overhead, NLL and free-form generated quality using frozen evaluation IDs.
5. Compare outcomes with the earlier 50k reference while controlling step count/data, and only then consider matched 50k studies or a new MoE/shared-KV combination.
6. Preserve all original checkpoints, ongoing inference, LTO tape, console hardware and other agents' untracked files.

**Measurement warning:** Training throughput is tokens processed/sec during learning. N64 inference throughput is generated tokens/sec in the physical console and must be independently measured, not inferred from the figures above.
