# Receipt: teacher-transfer Stage 3 ALM self-distillation trainer (2026-10-19 23:5x PDT)

Worker: Claude Sonnet (medium), task `2026-10-19_sonnet_task_teacher_transfer_alm_trainer_v1.md` from `t64-codesign`. Mac only: no GPU, no WRX80, no Qwen weights loaded, no model inference. **Nothing here is a quality result; the GPU run is the proof.** Labels: REPORTED = from the paper/code, ANALYTIC = arithmetic, UNVERIFIED = not run on the real stack.

## Delivered

| File | What |
|---|---|
| `experiments/teacher_transfer_v1/alm_loss.py` | byte-exact chunk alignment, boundary-mass statistics, ALM loss |
| `experiments/teacher_transfer_v1/alm_self_distill.py` | trainer (LoRA, trainable embeddings, schedules, checkpoint/resume, receipt, merged export, CLI) |
| `experiments/teacher_transfer_v1/tests/test_alm_loss.py` (8), `tests/test_alm_self_distill.py` (6) | CPU tests |
| `docs/research_notes/2026-10-19_teacher_transfer_gpu_run_sheet_v1.md` | Stage 3 section rewritten: smoke step, full run, post-run protocol, ANALYTIC cost |

`tt_common`, `transfer_init`, `teacher_bpb`, `subset_exact_scorer`, their tests, and `experiments/t64_quality/*` are untouched.

## Upstream first: what the sources say, and what I chose

Read: ALM paper (arXiv 2503.20083 v4, full text via `pdftotext`), tokenkit @ `bcacdef43fb01397ff562ed397bddf9c20273194` (2025-07-06, Apache-2.0, cloned to the runtime tmp dir, not into the repo).

| Item | Source locator |
|---|---|
| Alignment indices, chunk-level probability `p(x,i:j) := p(T(x)_{i:j} | T(x)_{:i})`, greedy alignment (footnote 7) | paper Sec. 3, Eq. "Alignment Indices", "Chunk-Level Probability"; `tokenkit/align.py` `get_alignment_indices` (l.19-190) |
| ALM objective: `f(p_T^{1/tau} \|\| p_S^{1/tau}) + f(1-p_T^{1/tau} \|\| 1-p_S^{1/tau})` summed over aligned chunks (binarised, an upper bound on the true f-divergence) | paper Sec. 3 "ALM Objective", App. E |
| Outcome-chunk debiasing `p_debiased = p(chunk) * sum_{e in V, e starts with b in B} p(e | prefix+chunk)`; alignment constraint: boundary mass >= gamma | paper Sec. 3.1 + Fig. 2; `tokenkit/training/losses.py` `compute_alm_loss` l.232-608 (`merge_by_space_prob` l.444-494, `append_space` l.521-537); `tokenkit/utils.py` `get_space_mask` l.68-91 |
| Hyper-parameters: LoRA alpha = r = 64, gamma = 0.1, tau = 100, f = KL, lr 1e-5, 20 k steps, 2 k warmup, linear decay, batch 64 x 512 tokens, no hidden-state loss for subword->subword | paper App. B (l.~1190-1210 of the text), App. C; `tokenkit/training/losses.py` defaults in `scripts/cross_tokenizer_distill.py` l.141-176 (`alm_mode = merge_by_space_prob+append_space`, `space_mask_mode = space+tab+newline+special`, threshold 0.1, numerator/denominator `chunk_count`); `configs/cross_tokenizer_distill.yaml` (lora 64/64, `train_embeddings: true`, binary_ce, tau 100, AdamW b2 0.95 wd 0.01 clip 1.0) |
| PyTorch guide | `docs/pytorch_alm_from_scratch.ipynb`: explicitly "naive": shortest chunks, no debiasing, no chunk merging; the loss itself is ~10 lines (`distance_fn` = binary CE with log1mexp, chunk log-probs by a matmul with a token-to-chunk matrix) |

**Decision: write our own PyTorch loss, no maintained PyTorch library exists.** tokenkit is JAX (Python <= 3.10 per the plan) and its PyTorch material is a tutorial notebook without debiasing/merging. I took the notebook's distance function and the tokenkit defaults as the spec and tested them. Two things made the reimplementation smaller than tokenkit's: both tokenizers are byte-level BPE, so a token's bytes follow from its vocab string and alignment is exact integer arithmetic (no byteify, no replacements table, no precomputed tokenizer-pair bias matrices), and one loss component means no GradMag.

## Paper vs implementation

| Paper / tokenkit | Here |
|---|---|
| shortest aligned chunks (shared token boundaries) | same: intersection of cumulative byte offsets of both token streams |
| merge until teacher boundary mass >= gamma = 0.1 (`merge_by_space_prob`, threshold from teacher) | same, computed from the teacher's softmax at each chunk end; a trailing run that never closes is dropped and counted `unaligned_bytes` (tokenkit keeps/zeros it implicitly) |
| `append_space`: add log boundary mass to both chunk log-probs | same; boundary set B = tokens whose first byte is space/newline/tab, plus special tokens (`space+tab+newline+special`) |
| `binary_ce` (training) / `f_KL` (paper) | `binary_kl` default (= binary_ce minus a teacher-only entropy term; identical gradient, tested; loss is 0 at the optimum), `binary_ce` selectable |
| chunk log-prob clipped to <= 0, eps = 1e-6 | same |
| mean over aligned chunks (`chunk_count`) | same, per micro-batch; micro-batch means are averaged for gradient accumulation (a slight reweighting vs a global chunk mean; negligible) |
| hidden-state loss, GradMag | not implemented (paper does not use hidden states for subword->subword; single loss) |
| LoRA via peft/flax | own 30-line `LoRALinear` (peft/transformers do not import on the Mac: scipy dlopen error), peft-default init (kaiming A, B = 0), applied to every `nn.Linear` under `layers.N.` with `min(in,out) >= r` |
| LoRA only | plus trainable embedding table (tied head follows), as tokenkit's `train_embeddings: true` |
| lr 1e-5 | default kept; **not tuned for a 248K->8K vocabulary change** (embedding rows may need `--embed-lr`) |
| `--ce-weight` | extra: optional next-token CE on the student's own tokenisation, default 0 (arm #1 is pure ALM) |

## Tests (Mac, CPU, `python3 -m pytest experiments/teacher_transfer_v1/tests -q`)

`23 passed` (9 pre-existing + 14 new). New tests, in the order asked for:

- **identical tokenizers -> same-tokenizer case**: `test_identical_tokenizers_reduce_to_per_token_case`: with one tokenizer on both sides, one chunk per token; with gamma 0 and no debiasing the loss equals the mean of per-token binarised KL computed by hand at tau 1; teacher = student logits give loss < 1e-9 and gradient < 1e-6 (also with gamma 0.1, debias on, tau 100). Note: the binarised per-token loss is the paper's definition for single-token chunks, not the full-vocabulary KL.
- **hand-built 2-tokenizer example**: `test_hand_built_alignment_known_boundaries` ("abcde": teacher `[ab][cd][e]`, student `[a][bcd][e]` -> chunks `[abcd][e]`, known token-to-chunk maps, last-token indices, chunk bytes) and `test_hand_built_loss_matches_formula` (loss against `a log(a/b) + (1-a) log((1-a)/(1-b))` with and without the debias terms; binary_ce vs binary_kl gradients equal).
- **gradient only into the student**: `test_gradient_flows_only_into_student` (teacher tensors with `requires_grad` get `.grad is None`; student main-path and boundary tensors get gradient; position 0 gets none); trainer test also checks every teacher and frozen-base parameter is bit-identical after 20 steps.
- **byte coverage exact**: `test_byte_coverage_exact_on_real_tokenizers` (5 texts incl. non-ASCII, 1-char): chunk bytes sum to the text's UTF-8 length, every non-bos position in exactly one chunk, chunk bytes equal the per-side token byte sums, chunks contiguous. `test_gamma_merging_and_unaligned_trailing`: with merging, aligned + unaligned bytes = total (2 + 2 of 4). Mismatched byte streams raise `AlignmentError`; the trainer skips and counts them (`test_misaligned_windows_are_skipped_and_counted`, literal `<|endoftext|>` in text).
- Also: `token_stats` against a naive log-softmax; boundary mask; padding invariance of the batch loss; LoRA merge equals the unmerged forward; LR schedules; stream resumes from its cursor.
- **trainer, tiny model** (`TinyHF`, 2 layers, HF-style names, tied head, two real BPE tokenizers 700/400 vocab, student embedding perturbed by noise): 20 steps, mean loss of the last 5 steps < 0.8 x the first 5 (values are ~1e-4 because a random teacher is near-uniform; the test is the direction, not the magnitude); `test_resume_reproduces_step21`: 21 steps straight vs 20 + checkpoint + rebuild + `--resume auto` + 1 step: all 21 losses, the history and the data cursor match (rel 1e-6).
- Real tokenizers, no model (diagnostic script in the runtime tmp dir, not committed; used 100 windows of 512 student tokens cut from FineWeb-Edu **eval** docs because that is the only local text, at the tokenizer level only, never for training): 0 of 100 windows misaligned; 4.82 B per shortest chunk = 1.03 teacher tokens = 1.22 student tokens; 3.96 B/student token, 4.68 B/teacher token; boundary-token sets: teacher 106,752 of 248,320, student 5,446 of 8,192; specials with 0 bytes: teacher 268, student 2.

## Cost (ANALYTIC, details in the run sheet)

Safetensors header: LM body 498.1 M, 248K embedding 254.3 M, student 506.5 M, LoRA r64 40.9 M, trainable 49.3 M. FLOPs for 1 B student tokens 3.3e18, i.e. 20 h at 45 TFLOP/s, 31 h at 30, 42 h at 22 (plan: ~30 h from 8ND with N = 0.63 B; the header says the body is 0.498 B, but the teacher's 248K-wide logits cost as much as the body). Memory: parameters + optimizer ~4 GB, activations unmeasured, plan target < 16 GB. The 100-step smoke measures both.

## Deviations and known limits

1. **Not run on Qwen3.5.** The checkpoint's architecture is `Qwen3_5ForConditionalGeneration` (vision tower, MTP head in the same file). `teacher_bpb.load_hf_causal_lm` (AutoModelForCausalLM) is reused for both models; whether it returns a text-only model, tied head, `get_input_embeddings`/`get_output_embeddings` and a `config.vocab_size` the trainer can patch is UNVERIFIED. `replace_vocab` patches `config.vocab_size` and `config.text_config.vocab_size`.
2. DeltaNet needs `flash-linear-attention`/Triton for speed; fallback path speed unknown; bf16 autocast numerics through DeltaNet unknown (fallback in run sheet 3a: fp32 10-step rerun).
3. LoRA target regex (`layers.N.` linears) is generic; names `in_proj_qkv/in_proj_z/out_proj` are read from the safetensors header (expect 150 wrapped modules), not from instantiated modules.
4. Teacher boundary-mass (gamma) merging drops each window's tail; with windows cut at arbitrary student-token boundaries a few % of bytes are unaligned per window. Reported in the receipt as `unaligned_bytes`; not yet measured on a real teacher.
5. Windows are independent (no packing, no cross-window context), 512 student tokens ~ 2 KB.
6. Checkpoint/resume is exact on CPU fp32; on GPU with bf16/fused AdamW bitwise equality is not expected.
7. `--export` (merge + `save_pretrained`) is untested beyond the merge arithmetic; `transformers` cannot be imported here.
8. Doc normalisation: text is NFC-normalised before windowing (Qwen's tokenizer NFC-normalises internally; ours does not), so both models see identical bytes. This changes non-NFC source text; the later BPB denominator for non-NFC eval text is the same caveat already noted in `teacher_bpb.py`.

## Open questions for the Lead

1. **Training text**: the Stage 0 sample (3,800 FineWeb-Edu docs, ~4.6 M tokens) is ~0.5 % of a 1 B-token run. Which ~4 GB train JSONL (G1 text, more FineWeb-Edu train shards, or a mix with code/math) does arm #1 use? Keep it disjoint from the eval sets and `val_rescore_v1`.
2. **Learning rate for the embeddings** (and overall): paper LR is 1e-5 with LoRA on a 2B model whose vocabulary was swapped for a similar-size one; here 248K -> 8K with 5 % FVT rows. The smoke run cannot tune it. Suggest a 3-way 300-step LR sweep (1e-5, 3e-5 with embed 1e-4) after the smoke passes, judged on the tail loss only if GPU time allows.
3. **Hybrid CE**: `--ce-weight` exists but is off; turn it on only as a separate arm.
4. Whether to also run the 2B-untouched cross-tokenizer KD arm (#3) with this same loss: it needs a teacher/student pair with different tokenizers, which is exactly what `alm_loss` + `make_batch` support (teacher = 2B, student = a 11M model trained from scratch); only a different trainer driver is missing.

## Addendum 2026-10-20: review fixes

- **fp32 merged export:** merge/cast helper promotes the student and merged LoRA weights to fp32; `merge_bf16_lost_frac` records the fraction of LoRA delta elements below half a bf16 ULP at their base weights. Run sheet scores fp32 as primary, bf16 as secondary, and requires fp32 downstream when BPB differs by more than 0.005.
- **Non-finite guard:** non-finite loss or clipped gradient norm skips the optimizer update, increments `counters.skipped_nonfinite`, logs the skipped step, and raises after three consecutive skips. The fatal path writes the counter to the receipt without writing a checkpoint.
- **Cache disabled:** teacher and student forwards pass `use_cache=False`.
- **Batch accumulation:** trainer rejects `batch_windows` not divisible by `micro_batch` with a clear `ValueError`.
- **Resume learning rates:** current `lr` and `embed_lr` replace saved optimizer base rates; differing current config values are logged.
- **Verification:** `/opt/anaconda3/bin/python -m pytest experiments/teacher_transfer_v1/tests -q` — **33 passed, 1 warning**, including the realistic `tau=100, gamma=0.1, debias=True` hand-formula case. Default Python 3.15 has no pytest and the repository Python 3.14 virtualenv has no PyTorch.
- **Not verified here:** real Qwen3.5 forward/cache behavior and HF `save_pretrained` export/load still require the real stack; CPU tests exercise the merge/cast/stat helper directly. No Qwen checkpoint or GPU was available or used.
