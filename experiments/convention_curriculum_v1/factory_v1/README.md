# Curriculum factory v1

Plan a bounded, original-P2-grounded diagnostic run (paths below are private):

```
factory plan --units 15 --p2-passages <p2-passages-v1.json> --author-model codex/gpt-6-luna --critic-model codex/gpt-6.1-terra --out <new-plan.json>
factory run --plan-file <plan.json> --out-root <new-run-dir> --tokenizer <repo>/experiments/g2b_tokenizer/p1_v1/tokenizer.json --tokenizer-sha256 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c
```

The P2 selection and the saved plan bind doc ID, original family, topic label, original document offset/length/hash and excerpt offsets/hash. Both planning and run verify the pinned P2 receipt, the full TRAIN manifest and the selected original bytes. The plan hash binds the route and sources to the resumable cursor. The frozen contract has no conversation/persona deficit cell; for those sources the planner uses the existing Ultra persona deficit cell, without changing the contract. P2 topic labels are automated, not fact or rights review; in particular `explicit_ultra_persona` does not establish Ultra facts. No DEV, EVAL or lockbox is used for source selection.

The explicit Luna/Terra fallback is **same-family** review, not independent admission; derived qualified rows and call receipts are labelled `critic_family: same-family` and `accepted_for_training: false`. The Qwen/GPT cross-family binding is also recognized, but its Qwen invoker is not implemented. Claude, Sonnet, self-review and other same-family combinations are rejected. Historical v1 Luna/Sonnet plans and receipts are preserved but cannot execute. A recognized route is not live admission or capacity.

The Codex adapter uses the existing standalone NAR: a fresh thread, empty scratch working directory, read-only sandbox, disabled web search and disabled dynamic tools. Provider built-in tools are **not** disabled. Receipts retain these controls and the plan-bound model identities. The existing burst pacer must report a fresh open tick before each unit; the last attempted pilot stopped before any model call because its tick was stale. Do not bypass a stale gate.

Forge smoke exports use provisional text counts, not native EOS serialization or training admission. `compile_qa_diagnostic_v1.py` separately compiles old T-39 unreviewed pairs, which are not P2-qualified. Generated same-family pairs still require native compilation, independent-family review, rights and leakage screening, and real manifest-bound admission before replay; none is implied by a source flag or topic label. The frozen checker, registry, roles and rights remain unchanged.
