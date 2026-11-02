# Executed v2: four native-teacher-token-piece-trained ASCII16K candidates

**2026-11-02, Mac CPU only, research-design source only.** Original method frozen commit `b5e4d87a`; HF trainer API list correction `d028d1ca` **before any candidate, tuning or reused diagnostic**. Independently verified aggregate SHA256 `536ba2a8bf6b194d40e6f3aa8da1f2aa60056b560f1abc00d5d1e4945e7f6962`; independent verifier `FOUR_NATIVE_PIECE_BPE_INDEPENDENT_OK`. Zero model weights, GPU or student head training.

## Teacher-specific source constraints and candidate artifacts

Design-only corpus: 20,499 original source-group-blocked design-training and 2,331 design-tuning; sample training only where `SHA256(source_doc_hash) mod3=0`, capped to 96 teacher-native token pieces/document, with model-specific domain weight replication. Train new HF ByteLevel BPE **only on emitted native teacher token-piece text**, so merges do not cross teacher-token boundaries *during training*. At inference on full text this boundary is not guaranteed. Original teacher BPE and output IDs untouched, all **new** student tokenizers have 16,384 IDs with EOS0/PAD1, 256 byte bases and exactly 16,126 learned ASCII merged pieces. A new student tokenizer always requires **new, matching student embedding/output-head weights**.

Both `ByteLevel(use_regex=false)` and `use_regex=true` were trained for each active model; all chose `use_regex=false` on design-tuning. Qwen3.6 and Groot have distinct corpus sampling priors and distinct student tokenizer SHA.

| Teacher | New native-piece BPE candidate SHA256 | Design score `C_s+0.25*(compression−1)` | Sampled native training-token examples |
| --- | --- | ---: | ---: |
| Nemotron3.5 | `e9557e6aec7aa11b2d845a3a89d03ddc3663318e7cba1426d2120a13289a503f` | **0.91306** | 1,314,816 |
| Groot-19B | `10f5e433631a37fbb17a7603e0510bf6501b3981f86400cae6e1e971b43a1f07` | 0.89664 | 1,545,504 |
| Qwen3.6-35B | `e90e313e6fb02b0859fcd4d3e225af8a271d6549ddfe415c0eb33ba98e4c1030` | 0.90008 | 1,664,544 |
| Ling-3.0-tiny | `b32c53ffd85bfb146c7a8d19d49eacda2c60aa7ff8cf3485dd28525a44fb9f95` | 0.89652 | 1,314,816 |

Original private output (write-once):

`/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/model_specific_piece_bpe_v2_run01/`.

## Reused web/Wikipedia diagnostics (EXPLORATORY, not independent confirmation)

**Important scientific caveat:** The version-1 teacher source-merge optimizer had already inspected this exact web/Wikipedia diagnostic set before version 2 was conceived. Its version-2 comparisons are exploratory/reused, **not a fresh held-out improvement or certified source-clean student training set**.

| Candidate | Web teacher-boundary C_s delta vs historical Ultra | Wikipedia C_s delta | Web compression | Wikipedia compression |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | **−1.250 pp** | **−2.468 pp** | 0.9954 | 0.9822 |
| Groot | −0.892 pp | −2.185 pp | 0.9769 | 0.9661 |
| Qwen3.6 | −0.163 pp | −1.228 pp | 0.9846 | 0.9766 |
| Ling | +0.037 pp | −1.054 pp | 0.9723 | 0.9599 |

The v2 native-piece method materially improves Nemotron versus the previous v1 source-merge method (which lost 5.55/7.57 pp web/wiki), but is worse than v1 for Groot/Qwen/Ling. Therefore the next exploratory cross-method selection (by identical **design-tuning objective only**) should choose **v2 for Nemotron, v1 for Groot, v1 for Qwen3.6, v1 for Ling**. Keep all alternate JSONs and receipts; do not report the *best diagnostic by cherry-picking* as independent proof.

## Status and next requirement

No candidate is a trained student checkpoint or proven superior at actual distillation. Frozen Ultra is retained **only as a measurement benchmark**; the owner explicitly requires four different **new** teacher-optimized student vocabularies. The selected variants need **their own** 131K/248K/248K/157K original full-output-head byte-prefix bridge, explicit EOS controls and eventual general-case continuation scorer. Candidate-matched embedding/head initialization and equal-budget licensed/source-clean student training are still future gates; C1 and the 27K research data must not be used for student TRAIN.

To repeat with private sources after a genuine new versioned design plan: `execute.py --out <new-private-folder>`; independent `verify.py --dir <original-run01>` is pinned to the original SHA, not automatically trusted on new outputs. Preserve original teacher tokens, private research input and all outputs at least through 2026-11-30.
