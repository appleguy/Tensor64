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
