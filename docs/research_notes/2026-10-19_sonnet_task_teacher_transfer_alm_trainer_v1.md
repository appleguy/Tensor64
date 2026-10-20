# Sonnet task: teacher-transfer Stage 3 trainer - ALM self-distillation of Qwen3.5-0.8B-Base onto our 8K tokenizer (2026-10-19 23:1x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Owner (22:3x, verbatim): "It sounds like moving the trainer model to the
same tokenizer is likely the better option, I don't think we should train our own teacher. Can you prove that this can work well and
keep the quality of the model? Launching work stream to choose and compare potential trainers. Evaluate things like compute and quality.
Imagine that you have any of the resources on either of the workstations available."

Read first: `docs/research_notes/2026-10-19_teacher_transfer_workstream_plan_v1.md` (rows #1-#3, Part A.4), the Stage 0 receipt
`2026-10-19_teacher_transfer_stage0_receipt_v1.md` and run sheet `2026-10-19_teacher_transfer_gpu_run_sheet_v1.md` (Stage 3 says the
trainer is "NOT written yet"). Reuse `experiments/teacher_transfer_v1/` (tt_common, transfer_init, teacher_bpb); do not change their
behaviour.

Scope: code + CPU tests on the Mac. No GPU, no WRX80 access, no training runs, no real-model inference on this Mac (GLM Full may be
decoding; do not disturb it). Downloads (papers, code) fine; `HF_HOME=/Volumes/NVM/Tensor64-Private/working/hf_cache`, never home/tmp.

## Do
1. Upstream first: read the ALM paper body (arXiv 2503.20083, Minixhofer et al., "Universal Cross-Tokenizer Distillation via
   Approximate Likelihood Matching") and the tokenkit repo (github.com/bminixhofer/tokenkit, Apache-2.0): the ALM loss definition,
   chunk alignment, the binarised/sigmoid likelihood matching and the threshold/temperature, any auxiliary losses used for
   tokenizer transfer (self-distillation into a new vocab), and the PyTorch notebook the README points to. Record locators (section,
   equation, file:line). If a maintained PyTorch implementation exists, use it (pinned) instead of writing one; say which you chose and why.
2. `experiments/teacher_transfer_v1/alm_loss.py`: the ALM loss in PyTorch for teacher (canonical Qwen tokenization) vs student
   (our 8K tokenization) of the SAME byte string: chunk alignment on shared byte boundaries, chunk log-likelihoods from both, the
   paper's matching objective. Unit tests: identical tokenizers -> loss reduces to the paper's same-tokenizer case; hand-built
   2-tokenizer example with known chunk boundaries; gradient flows only into the student; byte coverage is exact (every byte belongs
   to exactly one aligned chunk or is counted as unaligned).
3. `experiments/teacher_transfer_v1/alm_self_distill.py`: trainer for arm #1: student = Qwen3.5-0.8B-Base with the 8K embedding/head
   from `transfer_init.py` (tied), LoRA r64 on attention+MLP plus trainable embeddings; teacher = the frozen original 0.8B on its own
   tokenizer. Data = a text JSONL (FineWeb-Edu train docs from the plan; never the eval set rows). bf16, grad accumulation, cosine
   or WSD LR, checkpoints + resume, a JSON receipt (tokens, steps, loss curve, GPU, wall time, input shas). CLI matches the run
   sheet's intended shape. Tiny-model CPU test: a randomly initialised small HF-style model (the Stage 0 conftest pattern) trains for
   20 steps on 2 tokenizers and the loss drops; resume reproduces the same step-21 loss.
4. Update the run sheet Stage 3 section with the exact commands, a smoke step (100 steps, report tokens/s and peak memory before
   the 1B-token run), and ANALYTIC hours/memory. Mark everything not run as UNVERIFIED.
5. Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files, commit with
   `git commit -m "..." -- <paths>`; push to main. Receipt: `docs/research_notes/2026-10-19_teacher_transfer_alm_trainer_receipt_v1.md`
   (what the paper says vs what you implemented, deviations, test output, open questions).

## Do not
- Run anything on a GPU, touch WRX80, queue jobs, or load Qwen weights for inference here.
- Change `experiments/t64_quality/*` trainers or tokenizer files.
- Claim any quality result. Nothing here proves transfer works; the GPU run does.
