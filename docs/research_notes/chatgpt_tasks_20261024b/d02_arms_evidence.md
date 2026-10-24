class: writeup
decision: What the two unfrozen pre-registration arms (instruction mix in late pretraining; Mamba2/SSM hybrid) should contain and which published evidence supports each choice at small scale; t64-codesign writes the drafts, t64-training freezes and runs them once a GPU is admitted.
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Evidence base for two experiment arms: instruction mix in late pretraining, and a Mamba2/SSM hybrid

Owner words (2026-10-24, ~12:47 PM and ~1:00 PM): "Should we use Mamba2 or any other architecture? Is it right to say we need to pretrain and then instruction tune separate stages for this small model?" Owner selector answer: "Instruction mix in late pretraining (Recommended), Mamba2/SSM hybrid arm" (design and CPU work only until a GPU is admitted). Owner (1:3x PM): "question assumptions, go deep".

Context: ~90M-parameter decoder for a Nintendo 64 (RSP vector unit, INT4 weights streamed over a cartridge bus, tokens/s target 1-2). Current path is base pretraining then assistant-masked SFT. The compact-trunk training harness and bits-per-byte exact-once scorer are in the Q16 packet.

Read first (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64, read-only):
- docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md (harness, seeds 1996/1997, bytes-based exposure, scorer)
- experiments/t64_quality/train_sft_v5_from_base_v1.py (current base-then-SFT path)
- docs/HANDOFF_FALCON_RSP_SCAN_2026-10-03.md (Falcon-H1 Mamba2 hybrid ran on the console: 3.2 s/token, PI wait dominant)
- search docs/ for the T64CS long-context architecture ranking (SSM ranked 4th) and docs/research_notes/2026-10-20_vocab_cost_n64_v1.md (INT4 GEMV 120.66 MMAC/s, PI 14.8-19.5 MB/s)

Do, in order:
1. Instruction/chat data mixed into the last fraction of pretraining (mid-training, annealing, instruction-augmented pretraining): published evidence with ratios, fractions of tokens, loss and benchmark effects, and failure modes (format overfit, eval contamination, loss masking, forgetting), especially for models at or below 200M parameters. Primary sources only (papers, model reports from OLMo, SmolLM, MiniCPM, Phi, Qwen and others); say when evidence is from large models only.
2. SSM/Mamba2 hybrids at or below 200M parameters and contexts up to 2K: results versus transformers at equal bytes or FLOPs, where they help or hurt, state size and scan cost per token, behaviour under INT4 quantisation.
3. Design both arms for a CE-only bits-per-byte comparison on the compact trunk (bytes-based exposure, paired seeds 1996/1997 plus one more, exact-once scorer): factors, arm table, stop rules, what each arm would falsify. The existing base-then-SFT is the control.
4. N64 reading for each arm from repo evidence only: per-token RSP/PI cost levers and explicit UNKNOWNs. Label SIM / ANALYTIC / MEASURED; never present an estimate as measured.

Definition of done: arms_evidence_v1.md with a table "claim | source URL | applies at <=200M? | confidence", the two draft arm tables as appendices, and a list of what would change your recommendation.
Never touch: repositories (read-only), model downloads, GPU, other hosts, private data.
