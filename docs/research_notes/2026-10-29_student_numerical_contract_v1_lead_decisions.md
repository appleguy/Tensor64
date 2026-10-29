# Lead decisions on the Arch A numerical contract v1 (answers to its section 5)

**Status:** HOST / ANALYTIC / UNCLEAN decisions by the Tensor64 Lead, 2026-10-29. No independent review. They set the target for the standalone CPU
interpreter and for the exporter. They authorize no training, no deployment, no console run and no parity or quality claim.
Contract: `docs/research_notes/2026-10-29_student_numerical_contract_v1.md` (commit `dc666745`, SHA-256 `db6f9d66e6d15565acbdd672c5a379fd51a60c4704bfd251b16f016b9181c7dc`).

| # | Question in the contract | Decision | Reason | What would reverse it |
|---|---|---|---|---|
| 1 | Is Engram v2 enabled in the target graph? | **Yes.** The deployed target graph includes Engram v2 (orders 2 and 3, 4 heads, 64 values per head, 4-bit rows). The older `use_engram=false` flag refers to the older Engram and stays false. The interpreter reads an explicit manifest flag, so a no-Engram artifact loads and runs too. | Both running students are trained with `--engram-lr-mult 5.0` and the architecture's cartridge-streaming design depends on the tables. | Interpreter Run 1 finds that the checkpoints' Engram v2 block is untrained or all zero; then report it and I revisit. |
| 2 | Accept direct binary32-to-Q0.15 tile scales? | **Yes, as the only Arch-A export path.** The old half-precision bridge stays available as a labelled diagnostic and as the negative control. | It removes one rounding step and is the cheaper of the two to explain. The audit showed bridge route flips (3 and 5 of 1,110). | The full-graph route and output delta report shows a larger change than the bridge produced, or any scale rejects as unrepresentable. A quality result is not claimed either way. |
| 3 | Integer Q6 score selects the output token? | **Yes.** Lowest ID wins ties. Float logits are diagnostic only. | It is the only rule that is exactly reproducible on the console, and the audit found a case where float rounding changes the token. | The owner objects to deployed tokens that differ from the training-time float argmax in near-ties. |
| 4 | 256 or 512 visible context? | **256 visible tokens** (current token plus 255 predecessors). The `max_seq_len=512` field is the rotary position table length only. | The goal is 256 resident tokens, training uses sequence length 256, and the strict memory model is already over budget at 256. | A memory-fit result that leaves room for more, followed by a new state contract and new fixtures. |
| 5 | Deployed K/V representation? | **Not decided.** The CPU reference stays binary32. The 8-bit N64 form needs its own quantizer proposal, a memory and lifetime proof, and new parity fixtures. | No evidence yet for a rounding rule, and the memory budget fight (SCO-157, SCO-133) is unsettled. | n/a |
| 6 | Checkpoint and trainer migration? | **No retraining tonight, and the running reference and distillation runs are untouched** (recipe bytes stay immutable). Export those checkpoints through the direct-scale path and report the route and output delta against the bridge. Trainer changes (Engram row floor, router and gate semantics, operation order) wait for that delta report and my written approval. | A trainer change alters trained outputs, and the only students in flight are the evidence we have. | A delta report showing the old bridge checkpoints cannot be exported or compared. |

## Sequencing

1. Interpreter Run 1 (manifest reader) and Run 2 (numeric primitives against a separately written scalar oracle). Runtime, host only.
2. The Lead reviews the Run 2 parity gate before Run 3 begins.
3. Runs 3 to 5 follow only if time and allowance remain; otherwise they are picked up tomorrow.
