# Two-vocabulary GPU control — execution blocked pending data/replay binding

**Pass-4 update:** the intended 12K GPU arm is now `V:\Agentic\Tensor64\working\tokenizer_control_v1\refit-v3\bpe-12288\tokenizer.json`, SHA-256 `cb3f7457546e9428971eacca16bed3a334be7a782944fb154469877dd4dcb48b`, not the pass-3b tokenizer referenced below. Its fit and source pins are in `tokenizer_control_v1/refit-v3/NOTE.md`; the style cap covers identified factory generators only, not P1 authors or the single-generator TinyStories source. The 150M byte-matched replays, real-architecture CPU canary, CE/SeqKD fork bindings, correctness scoring command and runnable WRX plan are still missing. Do not launch the commands below; this is not the pass-4 executable control.

No GPU or WRX was used in this lane. This specifies the control, **not permission or an executable production launch**. `BAKEOFF_v2.md` identifies the selected refit 12K and p1 16K but also records that the selection panel is mostly document continuations, is already consumed, and the output-shaped fit's story and style-cap requirements were missed. Obtain an independent, source-family/near-duplicate-disjoint ≥600-prompt correctness lockbox with grounded references and actual stories; bind the stable, decay and SFT phase manifests and recheck all lockboxes. Do not use this tokenizer fitting corpus or deferred-critic drafts as admitted weight-training data.

## Geometry and inputs

Use the actual seed-1996 G2-B main-run architecture, `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json` (SHA-256 `e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92`), identical to `g2b-production-freeze-v1/pending/architecture.json`. It is d512, five groups × two physical layers × two loops, 10 top-1 experts, rank-128 untied output, and `engram_v2` order-2/3 tables. The config's `use_engram=false` disables the legacy implementation, **not** `engram_v2`. Run sequence length 256, notwithstanding architecture max 512. For 12K derive a separately hashed config changing only `vocab_size` to 12,288; reinitialize embedding/head and token-ID-dependent Engram state, never reinterpret 16K token IDs. Verify checkpoint/export/sampler and controls for each vocabulary.

Source tokenizer files on Vault:
- `tokenizer_choice_v2/bpe-12288/tokenizer.json`, SHA `a4c4fcb5e4fe13ab566a87dbb3596cdc9addefc665f7f49cc8dbcf33d7eb7a97`.
- repository `experiments/g2b_tokenizer/p1_v1/tokenizer.json`, SHA `21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c`.
- Screen panel `tokenizer_choice_v2/lockbox.jsonl`, SHA `3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957`, is **not** the required fresh independent correctness panel.

The correct base path for Vault assets is `/Volumes/Vault/Agentic/Tensor64/working/`; stage SHA-verified copies under a newly allocated WRX directory after admission, preserving raw-byte corpus and tokenizers. Path mappings and validated production manifests must be bound before commands can be final. `experiments/g2b_sft_design/PREREG.md` explicitly says the trainer command is a sketch pending loader, replay, source and SFT bindings. Its `E:\Tensor64\g2b\A\seed1996` and tokenizer paths are 16K production paths and must **not** be relabeled as 12K.

## Arms and execution

Use two seeds 1996/1997, paired by seed across vocabularies: four main runs of approximately 150M 16K-equivalent token positions each. Pin identical original UTF-8 source documents in identical per-seed order; match raw bytes as primary exposure and log actual student tokens, supervised labels, FLOPs, updates and wall time. Body initialization, MoE routing, Engram geometry, optimizer, schedules and curricula are identical. Fork each main checkpoint twice for approximately 5M tokens: (a) CE on accepted ordinary answers, (b) CE plus hard sequence KD replacing a fixed fraction with accepted Nemotron 3.5 Lightning post-trained answers, thinking off. Match prompts, byte exposure and optimizer work. Hard SeqKD is ordinary CE on vetted teacher text, **not** soft-logit loss; no thinking output or soft KD here. Save eight fork checkpoints.

Required pre-launch commands, executable after staging and environment setup (they inspect existing CLI and pin architecture; they do not launch training):

```powershell
Get-FileHash -Algorithm SHA256 'E:\Tensor64\experiments\teacher_transfer_v1\lightning16k_moe_engram_rank128_arch_draft_v1.json'
& 'F:\z-tools\python315\python.exe' 'E:\Tensor64\experiments\t64_quality\train_t64cs.py' --help
```

The following is the **existing upstream command shape only**, not an executable complete experiment; its data and replay must first be built independently for each vocabulary with the same ordered raw documents, and `--steps` adjusted for matched bytes. Do not run it unchanged or claim that it implements the paired forks:

```powershell
& 'F:\z-tools\python315\python.exe' 'E:\Tensor64\experiments\t64_quality\train_t64cs.py' `
  --data-dir 'E:\Tensor64\g2b\A\seed1996' --save-dir 'E:\Tensor64\runs\g2b_A_seed1996' `
  --tokenizer 'E:\Tensor64\g2b\tokenizer.json' --window-replay 'E:\Tensor64\g2b\A\seed1996\replay' `
  --arch-file 'E:\Tensor64\experiments\teacher_transfer_v1\lightning16k_moe_engram_rank128_arch_draft_v1.json' `
  --seed 1996 --steps 22900 --batch-size 32 --seq-len 256 --grad-accum 16
```

The exact complete, safe four-main/eight-fork command lines and their paths cannot be supplied until the byte-matched replay, fork checkpoint bindings and SFT manifests exist and are tested. The line above is copied from the repo prereg only to identify the real entrypoint and must not be mistaken for a 150M-token schedule or fork implementation. Obtain a CPU canary for role masks, explicit EOS, literal control safety, tokenizer binding, rank/Engram geometry, resume, replay identity and source SHA before GPU admission.

Benchmark sustained tokens/s on this exact architecture and final data path first. If below 55K tokens/s, reduce initial main runs to 100–120M equivalent tokens, classify them as a screen and extend if still incoherent. For nominal 640M total tokens, 75K tokens/s gives 2.37 GPU-hours and 55K gives 3.23 GPU-hours, excluding startup, retokenization, checkpoints, evaluation and variability. The historical J4 reference in the prereg is only 25,600 positions/s; at that rate 640M positions take 6.94 GPU-hours, before overhead. Measure rather than assume rates, and obtain resource and any spend admission separately.

## Metrics and decision

Score held-out answer bits per original UTF-8 byte: total answer NLL divided by `ln(2)` times answer bytes; controls excluded. Blind correctness on at least 600 fresh prompts, reporting matched-prompt paired intervals and each seed. Also measure EOS, early stops, length compliance and repetition; rendered-context clipping at 256; generated-token count multiplied by newly calibrated per-vocabulary N64 decoder and sampler latency; and complete RDRAM high-water including head, KV, scratch and tokenizer state.

A win requires the **same direction in both seeds** plus either ≥0.01 BPB improvement with paired interval excluding zero, ≥3 percentage points correctness improvement with supporting uncertainty, or ≥2% calibrated latency improvement without meaningful quality regression. Safety, stopping and memory fit remain hard constraints. A practical tie ships 12K only after noninferiority and fit are established. Wide intervals are inconclusive, not a tie; incoherent models or insufficient precision require extending both candidates, not forcing a winner.
