# SCO-266 host checkpoint: LFM2.5 Base 16K preparation

**As of:** 2026-10-29 23:48 UTC

**Evidence:** HOST CPU, **UNCLEAN**. This checkpoint is preparation evidence. It is not a trained model or a clean-data result.

## Verified tokenizer and role results

The common LFM2.5 Base tokenizer has 16,384 contiguous effective IDs, retains all 124 native added tokens, has no unknown token, and round-tripped every scored UTF-8 document. The tied row map contains 16,384 exact source-token rows. Source special IDs are remapped: PAD 124893→1, BOS 124894→16373, `<|endoftext|>` 124895→0, turn-start 124899→16377, and EOS/EOT 124900→16378. No source special ID is used as a resized-model ID.

The pinned 8B config remains `lfm2_moe`, hidden size 2,048, tied input/output embeddings, 24 layers, and 32 experts. The target config keeps the convolution, layer-type, and MoE fields. The tied table falls from 262,144,000 parameters (500 MiB BF16) to 33,554,432 parameters (64 MiB BF16), an 87.2% reduction.

The primary panel numbers below use Rust Tokenizers 0.23.3 and the final special-preserving tokenizer. Bytes per token (B/token) is UTF-8 bytes divided by encoded token count. Shared-boundary eligibility is the fraction of target token ends that also occur at a token end under the original 125K LFM tokenizer.

| Role | Documents / UTF-8 bytes | LFM 125K B/token | LFM 16K B/token | LFM 16K shared boundaries | Lightning 16K B/token | Lightning shared boundaries |
|---|---:|---:|---:|---:|---:|---:|
| Train panel | 4,096 / 16,344,028 | 4.69303 | 4.29556 | 91.4118% | 4.21857 | 89.2634% |
| Selection (Stage A) | 499 / 2,588,362 | 4.48039 | 4.02675 | 89.7363% | 3.94711 | 87.4621% |
| Confirmation (Stage B) | 2,499 / 8,660,815 | 4.51558 | 4.08675 | 90.3803% | 4.00146 | 87.9924% |

The predeclared choice is the LFM Global-mass candidate. Its train-panel boundary eligibility exceeds the Lightning 16K comparator by 2.15 percentage points; its bytes per token are 0.077 higher, so the metrics describe different tradeoffs rather than model quality. The candidate was selected using train-role construction metrics before any student score was viewed. Stage A and Stage B were read for tokenizer reporting only and were not training inputs in this measurement.

All 16,384 LFM target token strings have an exact source token-string match. The Rust score reports 16,310 exact strings for Lightning (74 unmatched). The custom Python reference score has hash `77ed6e4db69cf2d4ad7ad6a95fe10952907c703479dcdcf490f17674bcfc4944`; the Rust score has hash `32c14703f5f397c9fe05f89da2a80bae4f6c9a38eb4a26cb1545000cc80f3d3b`. Their token counts and boundary rates differ slightly. Use the Rust result as primary because it uses the tokenizer implementation used to load these JSON artifacts; retain the Python result as a separate reference, not as a second model-quality measurement.

On the train panel, the custom Python reference counted 41,063/41,063 single-token one-digit groups, 19,847/19,847 two-digit groups, and 23,955/28,493 three-digit groups. The Rust scorer's isolated fixtures agree for `1`, `12`, `123`, `1234`, and `123456789` (1, 1, 1, 2, and 5 tokens respectively). These digit figures are tokenizer diagnostics only.

## Item-level split proof

The UNCLEAN receipt-bound proof covers train (218,963 items), selection/Stage A (499), and confirmation/Stage B (2,499). It found zero item-key and zero normalized-content overlaps for each of the three role pairs; each role's normalized content was unique. The lockbox receipt and files were not opened, hashed, trained on, or scored. This proof therefore makes no lockbox-overlap or clean-data claim.

The proof artifact SHA-256 is `642aeca78ecd198a46b5e22655afd3c04f58ef32e0ff0d28b3e271a5305e3e1f`. The tokenizer panel score SHA-256 is `32c14703f5f397c9fe05f89da2a80bae4f6c9a38eb4a26cb1545000cc80f3d3b`.

## CPU verification

- Builder tests: 5 passed.
- Transplant fixture tests: 7 passed, including exact ID mapping, tied input/output rows, fixture save/load, round-trip, and negative cases.
- Package `--validate-only`: passed for the 8B config, tokenizer, and row-map hashes; the source checkpoint weights were not checked.
- The default Mac Python has no PyTorch installed, so no real Transformers LFM forward, save/load, or training run was performed. The local SCO-139 artifact tree inspected for this work contained tokenizer/config pins but no `model.safetensors`; the WRX copy was not checked.

## GPU continuation and measured-time gap

No GPU job or lease was started. The latest supplied read-only WRX snapshot (23:10:28Z) found both 4090s occupied, with GPU2 reserved for GLM. The coordination order is to let the active SCO-127 jobs checkpoint/release, run Source Worker A's SCO-265 teacher scorer, then take a fresh timestamped/hash-pinned WRX admission and atomic lease immediately before the SCO-266 8B transplant/healing run. No hardware polling or unrelated process action was done here.

The next 8B proof must load the verified native Base weights, compare logits at copied-token positions before writing the resized checkpoint, and record peak VRAM and wall time. A bounded healing run must report actual trainable parameter count, per-step time, trained tokens and UTF-8 bytes, loss, and byte-based heldout scoring on unchanged nonlockbox bytes. No measured step rate exists yet, so an end-to-end estimate for 10M/50M/100M tokens or a 24B run would be unsupported. The 24B variant remains unlaunched until an 8B proof and separate safe admission.

## Residuals retained on every artifact

- 178 train-role and 4 validation-role historical HMAC hits remain unmapped.
- 297 train-role and 2 selection-role lexical candidates remain excluded without independent disposition.
- No complete semantic, source-family, or all-turn SFT contamination audit is claimed.
- The lockbox role was not opened, hashed, trained on, or scored.
- No clean-data result, teacher quality result, or trained checkpoint is claimed.

## LLM Wiki filing summary

File this in the Tensor64 section of the LLM Wiki: the CPU-verified common 16K LFM2.5 Base tokenizer and tied-row map are ready for the 8B path; the final special-preserving tokenizer was rescored with Rust Tokenizers on the predeclared train panel; and train/Stage A/Stage B receipts are pairwise item/content-disjoint. Link this report, [the SCO-267 tokenizer report](lfm25_vocab16k_report_v1.md), the private bundle at `/Volumes/NVM/Tensor64-Private/working/training_panel/lfm25_vocab16k_20261029/`, and the split-proof artifact. Keep the work labeled UNCLEAN with the residuals above. The actual 8B weight transplant, healing run, teacher soft-label generation, and matched student comparison remain for the next admitted GPU slot.

## Manually loaded skills

Loaded by hand: `n64-corpus-navigation`, `n64-platform-overview`, `n64-reference-research`, `n64-reference`, `n64-corpus-retrieval`, `tensor64-codesign`, `t64-ml-research`, `t64-training-knowledge`, `tensor64-branch-workflow`, `tensor64-evidence`, `tensor64-local-agent`, and `paperclip`.

Skipped on purpose: `z-agent-tensor64-hil`, PI/DMA, RDRAM/RI, cache/DMA, RSP, SummerCart64, Expansion Pak, physical measurement, emulator, and console-loop workflows. This checkpoint contains no HIL, N64 subsystem, or console operation. The current canonical checkout's AGENTS.md permits shared `main` work and own-path commits; that task-specific repository rule took precedence over the older linked-worktree prescription in the generic branch skill.

## Resume checkpoint — 2026-10-30 03:45 UTC — HOST / UNCLEAN

SCO-265 is now `done`: Source Worker A reports the admitted 8B BF16 versus published Q4_K_M teacher comparison and post-run audits completed. SCO-269 is also `done`, with the current WRX policy hash reconciled and only the exact records 1284608, 1284691, and 1284957 excluded under its recorded run-scoped disposition. Those status changes clear the shared queue dependency; they do not supply an admission or lease for SCO-266. GPU2 remains untouched.

I corrected the SCO-266 CUDA preflight so it no longer treats a raw read-only WRX capture plus a separate lease file as launch authority. The model runner now requires a versioned `tensor64-wrx-admitted-launch-v1` receipt written atomically by the approved host supervisor only after a fresh current admission and matching lease. It checks receipt and capture SHA-256 hashes, 300-second freshness, captured GPU index and UUID, current canonical lease row and holder, reconciled policy hash, exact event-disposition authority, zero other fatal events, pinned supervisor/spec hashes, and that the model process is a direct child of the supervisor. The raw capture remains evidence; the receipt attests the admitted launch state.

The focused Mac CPU suite passed 8 tests; its real PyTorch gather fixture was skipped because Torch is not installed in this Mac environment. The focused WRX Windows CPU suite passed 9/9 with `CUDA_VISIBLE_DEVICES=-1`, including the real `L=4` PyTorch gather fixture and the receipt/freshness/lease checks. WRX Torch emitted its existing NumPy 1.x versus NumPy 2.2.3 ABI warning, but all tests passed. The gate tests verify that a raw capture cannot pass as an admitted receipt, expired receipts fail, and changed lease ownership fails. The receipt checks are synthetic contract tests, not live admission. No current WRX admission, receipt, or lease has been created, and no model weights were loaded. WRX Lead has been asked on SCO-269 to confirm or provide the approved receipt producer/schema before launch. The 8B transplant, healing, LFM2.5 soft-label generation, and student training remain unrun; no step-time estimate is supported.

**Wiki filing summary:** the 16K tokenizer, split proof, and synthetic transplant fixture remain CPU-prepared and UNCLEAN. The resume change makes the 8B runner require an atomic, versioned admission receipt tied to its current lease and refuses raw snapshots as authorization. Evidence: `experiments/teacher_transfer_v1/lfm25_base_vocab16k_heal_v1.py`, `experiments/teacher_transfer_v1/tests/test_lfm25_base_vocab16k_heal_v1.py`, and this report. The host supervisor must issue the matching receipt at actual launch; none exists yet.

Manually loaded for this resume: `n64-corpus-navigation`, `n64-platform-overview`, `n64-reference-research`, `n64-reference`, `n64-corpus-retrieval`, `tensor64-codesign`, `t64-ml-research`, `t64-training-knowledge`, `tensor64-branch-workflow`, and `paperclip`. Hardware-in-the-loop, console and subsystem-operation skills were skipped because no console or N64 subsystem operation is part of this task.

## 8B Base 16K transplant proof — 2026-10-30 04:30 UTC — HOST / UNCLEAN

The approved v7 WRX supervisor and receipt producer now match their pinned SHA-256 values (`245d14af0bb76b2834006d09aac596972c51ff6d8b53bc64dcf01552dabd166b` and `631924a8130391bde159571d1b5d7254609eb6cd2b3e4b000b89a88283024fd6`). A new GPU1 admission for SCO-266 was captured at `2026-10-30T04:29:46.854307Z`; the supervisor atomically acquired the matching lease, wrote the versioned receipt and capture, launched one child, then released the lease after exit 0. The receipt SHA-256 is `2d44d1cf41a52e14e91f7f526c1ccbf868bc85e36341f32e80bc249a32d436d0`; its capture SHA-256 is `8b541b3131a8b8db49c1379287af1cb174b4eccb4401929099cf61924b1c5dd2`. The capture binds GPU1 index 1 to UUID `GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9`, the reconciled policy SHA, exact event exclusions 1284608/1284691/1284957, and zero other fatal events.

Before launch, a CPU-only WRX hash pass verified the native source files: `model.safetensors` (16,936,006,912 bytes, SHA-256 `9a57e48f4f70c56d4a2c7718de5cd89bee5c0402ee74b4e5da3ec519192b5c77`), source config SHA-256 `95073c73f8c3e2ff746a562cf5953059859db53620ebfe6f575430f6567e5aa3`, source tokenizer SHA-256 `c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689`, and SCO-139 weights receipt SHA-256 `a4608b055b359acdaed188e7cd7f38d1180eb3452af8314b521835d3acfb43ab`. The 16K package was staged onto the WRX-readable Paperclip share because the private-volume alias on WRX points to an unavailable Vault path; all five staged package files match their source hashes, and WRX `--validate-only` passed.

The real `LiquidAI/LFM2.5-8B-A1B-Base` BF16 model loaded, copied the 16,384 selected source rows into a tied input/output table, and ran a synthetic 23-position copied-token forward comparison. Maximum and mean absolute difference for the copied next-token logits were both exactly 0.0. The checkpoint was saved in four `safetensors` shards at `E:\Tensor64\sco266\run_20261030T0429Z_gpu1_isolatedpy\teacher16k`; the model manifest pins every output file hash. Its manifest SHA-256 is `d325b3978332a2cc057c818232ceaffeafcf21852c4f92bac3900a6348f54836`. Peak measured VRAM was 24,102 MiB across 12 samples. The model shards remain on WRX; the small receipt, capture, manifest, tokenizer/config, and supervisor records were copied to `/Volumes/NVM/Paperclip/workspaces/tensor64/sco266/run_20261030T0429Z_gpu1_isolatedpy/` with matching hashes.

Three preceding launch attempts ended before any model weights loaded: the Windows virtual-environment launcher added an intermediate process that failed the direct-child binding; the private-volume package alias was unavailable on WRX; and the base interpreter imported a mismatched system `torchvision`. The final run used the base Python with site initialization disabled and the existing teacher virtual-environment packages on `PYTHONPATH`; CPU fixtures confirmed the direct-child binding and the `Lfm2MoeForCausalLM` architecture mapping. Each failed supervisor run released its lease. No raw snapshot was treated as authorization.

This is an initialization and forward-parity proof only. No optimizer, healing step, teacher soft-label generation, heldout byte loss, Stage A/Stage B quality score, student training, or model save/reload verification was performed. The 24,102 MiB peak leaves little VRAM headroom, so a memory-aware training implementation and a measured short-step run remain necessary before making any healing or throughput claim. The lockbox was not opened, hashed, trained on, or scored. Results remain **UNCLEAN** with the four residuals listed above; no clean-data or model-quality result is claimed.

**Updated Wiki filing summary:** the common LFM 16K tokenizer and item-level split proof remain CPU-verified; the exact Base 8B BF16 teacher now has a real, tied-row 16K transplant and copied-token full-model forward proof with zero logit error. Evidence is in `lfm25_base_vocab16k_heal_v1.py`, the focused CPU tests, the saved UNCLEAN manifest, and the run records under `/Volumes/NVM/Paperclip/workspaces/tensor64/sco266/run_20261030T0429Z_gpu1_isolatedpy/`. Next: implement a reproducible, train-role-only healing path sized to the measured WRX memory, then generate and validate LFM2.5 distillation targets; do not use the lockbox or claim clean data.
