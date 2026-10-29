# Independent review: rebuilt production P1 mapping

## Verdict

**Pass for the assigned mapping-integrity checks.** The full compatibility proof accepts the existing production P1 array after rebuilding it from the pinned tokenizer bytes. It rejects a rehashed ordinary-row edit, a count-preserving swap of ordinary rows, and policy metadata substitution. The actual production EOS and added-token policy also validates.

This is a focused HOST-side CPU/tokenizer correctness review. It does not establish student quality, probability-mass coverage, clean-data status, or any EMU, SIM, or PHYS execution result.

## Revision and source integrity

- Reviewed commit: `fba6a8344b5fa146cd7f9b181dc8670ce1939aff` (`Bind rebuilt P1 semantics in target proof`).
- The canonical checkout was at `2552c2eb58305894796fa0b56453b465e9e20c76` during final evidence capture; the reviewed commit is its ancestor. The reviewed implementation, builder, fixtures, and dependencies had no worktree edits and matched the reviewed commit (`git diff --exit-code fba6... -- <reviewed paths>` returned 0).
- The review changed no implementation files. The independent challenge harness is [review_fullmap.py](review_fullmap.py).

SHA-256 of reviewed source files:

| File | SHA-256 |
| --- | --- |
| `experiments/teacher_transfer_v1/lightning_target_compat_proof_v1.py` | `1ddb1d623c2a199963aabb291acb5f7d70cb8ae1e15c3eed587ee5c3233b7999` |
| `experiments/teacher_transfer_v1/teacher_p1_map.py` | `f89c0763678696616424a565520d64c011f4d358437aa8b86eb277af50721def` |
| `experiments/teacher_transfer_v1/tests/test_lightning_target_compat_proof_v1.py` | `c7fc954057588f44e86050b6543d8f31a5e9527870f6d6bc8ec731cdde40990a` |
| `experiments/teacher_transfer_v1/tests/test_teacher_p1_map.py` | `5d26b9c06d299e6b1f422d3648a8651012c4faf0a3770b1b4de6c109628059af` |
| `experiments/teacher_transfer_v1/kd_cache_v1.py` | `2be26d8d73495dadc202b65850bd9f898871b6a760882a78ad79a11a8b080d1b` |
| `experiments/teacher_transfer_v1/subset_exact_scorer.py` | `e9207c6f52b57a1bfaa3469b124035df183fb5ebe7fd2d1f72da4598aeb8e136` |
| `experiments/teacher_transfer_v1/tt_common.py` | `1a054834ac90f81280dce1480c8713a2f1de44b63f0e2fe0f511d7dbb44e5bb6` |
| `docs/review/sco-73-production-p1-map/review_fullmap.py` | `8192abc09649f71de69b72e2bf633086a14fa094f67430b929d1f39e5426d7bc` |

The production projection remains pinned at `b9df9a9f9af13db3e1a1f2092fc90286b0976bad05aae0fe7c29d3747bf7342e`. Its metadata SHA-256 is `a7b2d95c0ff40a535bd2c7a2cc7f33c994170867a87487e8c070a9232ec834e5`.

Pinned tokenizer SHA-256 values matched the proof constants:

- Source: `69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a`
- Teacher: `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`
- Target: `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`
- Synthetic fixture: `0d1847e96352adaff00bef83a677b3c859463c03e5b77160a46e55ece96ee893`

## Checks and results

Focused compatibility suite, run once from the canonical checkout:

```sh
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Coding_Projects/Tensor64/.venv/bin/python -m pytest -q -p no:cacheprovider experiments/teacher_transfer_v1/tests/test_lightning_target_compat_proof_v1.py
```

Result: **28 passed in 3.74s** (Python 3.14.8, NumPy 2.5.4, tokenizers 0.23.2, pytest 9.1.1). This suite includes the guarded tokenizer-only imports; its import hook rejects any attempted `torch` or `torch.*` import while loading `teacher_p1_map` and the compatibility proof, and confirms Torch is absent from `sys.modules`.

The mature builder route is `teacher_p1_map.build_p1` → `subset_exact_scorer.build_map` and `kd_cache_v1.build_projection`; the proof now rebuilds this complete map using the pinned tokenizer bytes and compares the projection and builder-defined policy metadata.

Independent full-map challenge command:

```sh
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Coding_Projects/Tensor64/.venv/bin/python docs/review/sco-73-production-p1-map/review_fullmap.py --out /Volumes/NVM/AI_Agent_Runtime/tmp/sco73-p1-fullmap-review-20261028
```

Result: **PASS**. The harness accepted the production array and rejected all three self-consistent forgeries:

1. Changed ordinary row `1000` from target ID `2` to `3`, recomputed the array digest, and retained the mapped-row count. Full proof rejected it against the rebuilt map.
2. Swapped ordinary rows `1000` and `1001`, preserving the sorted projection values and mapped-row count, then recomputed the digest. Full proof rejected it against the rebuilt map.
3. Kept the production array and its digest unchanged, substituted metadata policy `text-no-added-v1`, and ran the full proof. It rejected the substituted `policy` field against rebuilt metadata.

Production added-token check: teacher EOS ID `2` maps to target EOS ID `0`; the teacher tokenizer has 1,000 added tokens, exactly 999 non-EOS added-token rows are excluded, and only the explicit EOS pair is retained. The original proof returned `mapping_rebuilt_from_pinned_tokenizers: true` and passed `validate_added_token_exclusions`.

Raw adversarial arrays, metadata, the accepted proof JSON, and `challenge-results.json` are preserved under `/Volumes/NVM/AI_Agent_Runtime/tmp/sco73-p1-fullmap-review-20261028/`. The result JSON SHA-256 is `430a1d5962886ffaed84e93be29dd0835c7ddb2a8e1098c9fd19062f9c295f04`; the accepted proof JSON SHA-256 is `4fae5a282d2bf2348e756616cc0ea05f13a6e5c2714fe16ec0eb4685c4cc586a`.

## Limits

No model inference, weights, GPU, training, private or held-out corpus/text, browser, emulator, simulator, or physical-console action was used. This does not measure student quality or probability mass, validate real split membership or token streams, or prove any EMU/SIM/PHYS behavior or throughput. The result is a mapping-correctness review only.
