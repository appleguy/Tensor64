# Turn 9: checkpoint-schema correction and adversarial gate proof

**Mistake found in turn 8:** `train_t64cs.py` saves checkpoints with **`arch: "t64cs_hybrid"`** (string), **`arch_config: {...}`** (dict), and **`model_state_dict`**. The turn-8 metadata gate incorrectly treated `arch` as a dictionary and required `tensor_shapes` to contain *only* eight Engram rows. A source-shaped, full-header receipt **crashed with `AttributeError`** instead of returning a valid verdict. Its raw-hash witnesses were also self-asserted, not recomputed, and it omitted checkpoint-to-build checkpoint-SHA and ROM-SHA joins.

**Most valuable completed increment:** Task-directory drafts:
- `turn-9.checkpoint_schema_and_adversarial_gate_audit.md`: full source-audited review, false-pass/false-fail taxonomy, canonical three-source byte/provenance requirements and minimal safe implementation handoff.
- `turn-9.source_shaped_admission_DRAFT.py` (229 lines): reads source-shaped `arch_config`, checks the exact **Engram table subset** while tolerating unrelated state-dict tensors, recomputes all **24** witness hashes from pinned C multipliers and token triples, verifies geometry plus more receipt cross-links, and still reports only **`METADATA_CONSISTENT_ONLY`**, never real parity.
- `turn-9.synthetic_adversarial_DRAFT.py` (115 lines): **executed CPU-only** with fabricated receipts and the pre-existing task-local witnesses. **PASS:** one synthetic metadata baseline, reproduction of old gate's `AttributeError`, **10 expected rejections** (including legacy C modulus, changed tokenizer SHA, incorrect checkpoint shape/rows, forged witness, duplicate table and malformed arch), plus an explicit demonstration that fabricated matching SHA strings can still pass a *metadata-only* gate.

**Evidence:** Direct read-only `train_t64cs.py` and `t64cs_hybrid.py` source verification and CPU-only task-local harness; no actual checkpoint/tokenizer/ELF/ROM bytes read, no independent C parity, GPU, teacher inference, SD or N64 device use. No repository changes or commits.

**Remaining:** Independently hash and inspect a real checkpoint, extract the compiled ELF/ROM prime-profile constants from actual bytes, produce and validate a trained INT4 SD bank, freeze Q16 Engram context, and measure paired exported CE/KD quality. This cannot be declared complete.

STATUS: CONTINUE
