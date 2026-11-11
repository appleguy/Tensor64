# E3 v2 tokenizer comparison: red-team result

**Done locally; GPU release BLOCKED.** Reviewed the design, the named pipeline/queue code, the shared trainer and fused CE implementation, upstream tokenizer notation and lane outcomes. No training, model server, WRX80 access, SC64 action, flashing, or remote job cancellation was performed. **The existing remote jobs 300/301/310/311 were not actually held or updated; their execution state is unknown.** All writable changes remain in this directory.

## Changed

- `E3V2_DESIGN.md`: pre-registered comparison contract, power estimates, release gates, contamination checks, byte-vs-token/exposure constraints, explicit bounded decision rule, and model-size audit.
- `e3_mellum/build_stream_panel.py`: select seeded bottom-hash K after scanning *every* document in each family instead of the first K modulo hits. This requires a **new remote panel + hash + spec**, not the old SHA `2acb441d...`.
- `e3_mellum/eval_stream.py`: all targets still scored once; default context=256/stride=256 aligns to training windows and costs O(tokens/256) forwards rather than O(tokens) 256-token forwards. Optional `--stride 128` (overlap) and `--stride 1` (exact sliding) are explicit. Records family-mix nats/UTF-8 byte, exact document SHA, per-document NLL for paired uncertainty, and scoring protocol. Limits queue-log summary rather than printing every document.
- `e3_mellum/test_eval_stream.py` and new `e3_mellum/test_build_stream_panel.py`: count full/strided forwards, verify no lost content targets, family metric consistency, global-order-independent panel selection and quota errors.

## Flaw register

| Severity | Flaw | Fix / remaining condition |
|---|---|---|
| P0 | Ordered-shard-biased held-out sample | **FIXED in local panel builder**; must rebuild/hash and replace old remote panel. |
| P0 | Training/validation near duplicates, common templates, and multi-shard overlap | **BLOCKED**: full raw-corpus duplicate-cluster and 64-token-shingle audit; exclude all matching train documents from both arms and freeze exclusion manifest. One sampled window/family is not sufficient. |
| P0 | 391-answer panel may appear in pretraining instruct/fineweb or share SFT templates | **BLOCKED**: audit prompts, answers, combined examples and templates against every train document and final-stage SFT; quarantine contaminated clusters before answer BPB. |
| P0 | Equal-weight *microbatch means* instead of per-real-target CE; trainer uses `chunked_fp32_cross_entropy` mean then divides by grad accumulation | **BLOCKED**, shared trainer is outside writable lane. Proposed smallest fix: weight microbatch mean CE by `valid_micro / total_valid_in_optimizer_update` (separate original auxiliary scale), and compare gradients against global masked CE on a CPU fixture. |
| P0 | V1 single-seed and heuristic decision underpowered; paired answer-BPB SD = 0.47, not 0.27 | **FIXED in design**: powered paired-seed validation-NLL primary and a `NO WINNER` option; answer BPB a guardrail. |
| P0 | Checked-in arch is not ≤100M total parameters | **MEASURED, unresolved target fit**: 932,138,496 parameters *per arm*, including 805,317,632 EngramV2 table params and 126,820,864 non-table params; estimated deployed table 427,824,992 bytes; verify intended total/resident/active cap. Both arms match. |
| P0 | Possible C16/T16 or old-path identity mismatch | **BLOCKED**: assert actual tokenizer SHA, provenance, vocabulary, control IDs. C16 is frequency/dependency closed; T16 is source-merge prefix, distinct experiments. |
| P1 | Near-quadratic-evaluation work in long held-out documents | **FIXED locally**: train-matched nonoverlap default, optional expensive stride sensitivity, CPU-tested. Refresh remote evaluator SHA. |
| P1 | Per-token metrics, family document proportions, and unknown family-bytes mix | **FIXED eval**: same UTF-8 bytes, family nats/byte and fixed `(.45,.20,.33)/.98` aggregate; **PENDING** actual per-family train-byte accounting and weighting. |
| P1 | Same 256 token context has different byte history; more C16 tokens/byte | **DEFINED**: 256-token deployed-context primary, separate matched-byte-context sensitivity (implementation pending). |
| P1 | Learning-rate warmup, QAT and WSD tied to steps despite variable raw bytes/step | **DEFINED, trainer pending**: cumulative-byte schedule or locked per-seed byte exposure/hash audit and ≤1% dose tolerance. |
| P1 | Closed training dataset can repeat and 100-step SFT is not epoch-controlled; no disjoint dev set | **BLOCKED**: decode-byte/unique-text inventory, cluster-disjoint dev and locked test; stop/extend only on dev, matched SFT unique rows/bytes last. |

## Sizing and resolution

**Measured source storage:** 276,422,632 + 175,104,904 + 50,202,088 = **501,729,624 uint16-shard bytes** (250,864,812 16-bit slots incl. EOS), **not 501.7 MB of decoded training text**. Decoded unique UTF-8 training bytes `B_train` are **not measured**; corpus passes must be computed as consumed raw bytes / `B_train`, not from `.bin` sizes.

**Measured first CPU full-geometry sampler update:** 873,450 UTF-8 bytes; 204,946 P16 / 219,641 C16 real tokens; 262,144 padded positions each arm. Token-position occupancy **78.18% P16, 83.79% C16** (not GPU core utilization); C16 **7.17%** more tokens for the same bytes.

| Steps per seed per arm | Projected decoded UTF-8 bytes/arm | Padded positions/arm | Projected hours/arm at 60k / 42k / 20k padded tok/s |
|---:|---:|---:|---:|
| 2,000 diagnostic (currently staged) | 1,746,900,000 | 524,288,000 | 2.43 / 3.47 / 7.28 |
| **4,000 fixed endpoint** | **3,493,800,000** | **1,048,576,000** | **4.85 / 6.94 / 14.56** |
| 8,000 (not approved without unique-text audit) | 6,987,600,000 | 2,097,152,000 | 9.71 / 13.87 / 29.13 |

All byte totals project from **one** sampled update. Actual observed historical jobs 130–133: 21,325 / 42,136 / 41,934 / 39,964 padded tok/s; CPU retokenization and compile/eval/checkpoint overhead are extra. Predicted compute-only step times: **4,369 ms @60k**, **6,242 ms @42k**, **13,107 ms @20k**. **No GPU utilization or step-time measurement was taken in this review.** A synthetic 512-target CPU eval fixture measured median **0.243 ms / 2 forwards** at stride 256 versus **10.504 ms / 512 forwards** at stride 1 (**43.23×** speed difference; fake uniform model, not GPU throughput).

**Power:** practical effect `|Δ_val| ≥ 0.010 nats/byte` using same raw documents, per-family fixed mix; `Δ_val=C16-P16`. At 80% power, two-sided 5% alpha, optimistic normal approx `n=ceil((2.80*paired_SD/0.010)^2)`: paired `val_nll/byte` SD **0.005/0.010/0.020** needs approximately **2/8/32 paired seeds**. **Actual val_nll paired SD is unknown**: freeze dev-only pilot with 4 pairs at 4k steps, choose 8–32 confirmatory pairs via dev SD, and evaluate locked test once/seed. Eight 4k-step seeds cost **38.8–116.5 GPU-hours per arm** (two arms concurrently if available). V1 paired answer-BPB SD 0.47 gives ~**0.326 BPB** normal 95% CI half-width for 8 seeds, far too noisy for a subtle answer-BPB primary.

**Single testable decision statement:** at 4k byte-audited steps across dev-powered 8–32 matched seeds on duplicate-clean locked panels, select **C16** iff mean paired family-mix `Δ_val ≤ -0.010 nats/byte`, upper 95% paired-seed+cluster CI < 0, no family mean regression > +0.050 nats/byte and mean paired `Δ_answer_BPB ≤ +0.100`; select **P16** iff `Δ_val ≥ +0.010` and lower CI > 0, or a family's lower 95% CI > +0.050 or answer BPB lower 95% CI > +0.100; otherwise report **NO WINNER** and use P16 only as a provisional operational fallback, never claim a proven tokenizer result.

## Exact local verification commands

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest -q experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.test_eval_stream experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.test_build_stream_panel experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.test_paired_schedule experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.test_stream_documents
git diff --check
git log -1 --oneline
```

**Verified:** **7/7 tests pass**, no whitespace errors. No remote experiment was run. The repository has independent files from other active agents; only the five code/design paths listed above and this RESULT.md belong to this commit.

**Single next step:** pipeline owner **must stop/hold WRX80 queue jobs 300/301/310/311 before GPU admission**, then complete the preflight gate (full-corpus raw-byte/duplicate audit and new dev/test panel, C16 identity, global-target CE fix) and rehash/re-stage new scripts; this local review did **not** change their remote state.
