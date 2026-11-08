# Curriculum factory v1

The existing Forge-backed factory can **plan** explicitly bound routes; it cannot currently execute model calls. For example:

```
factory inspect --units 4 --author-model codex/gpt-6-luna --critic-model native-fleet/qwen@qwen3.8-27b-3090
factory plan --units 4 --author-model codex/gpt-6-luna --critic-model native-fleet/qwen@qwen3.8-27b-3090 --out <new-private-plan>
factory run --plan-file <private-plan> --out-root <private-run-dir>
```

The inverse Qwen/GPT route is also configurable. These identities and their distinct model families are recognized in the existing routeq catalog; recognition is **not** live admission or model availability; the Qwen selector binds the catalog route to the named model, which a future adapter must verify against the actual deployment. No Claude/Sonnet, unknown model or same-family critic is permitted. Plans bind model identity, family and unit route under schema v2; run uses the saved binding and rejects CLI overrides. Cursors and reports bind the plan SHA. Historical v1 Luna/Sonnet plans and receipts remain unchanged but cannot be executed under this policy. A future live adapter must additionally bind the resolved deployment identity and verify capacity.

The CLI now supplies a Codex standalone NAR adapter (`--invoker nar`, default): one new thread per call, read-only sandbox, web search off, and NAR dynamic tools disabled. Provider built-in tools are **not** disabled; the receipt says so. The Qwen adapter is not yet implemented, and its existing route was unreachable during this pass. These settings do not replace independent output/rights/leakage screening. No model call was made. Authoring is still held pending integration of original P2 TRAIN manifest-bound sources; the current planner still uses the legacy source registry. `ready` in a plan means legacy source-count capacity only, not authoring readiness. Source approval and the old credited registry do not establish P2 TRAIN membership.

The factory's smoke export is provisional text counting, not native EOS serialization or training admission. `compile_qa_diagnostic_v1.py` separately compiles the old T-39 pending pairs using the candidate tokenizer and G2-B assistant masks and EOS. Its output is explicitly unreviewed and not for training; the old sources have not been established as P2 TRAIN members. There is no admitted Q&A replay or production receipt here. The frozen checker, source registry, roles and rights are not modified.


`select_p2_qa_sources_v1.py` selects private, hash-verified P2 TRAIN excerpts across the five manifest topic labels. The classifier labels are not evidence of factual relevance or rights clearance: in particular, `explicit_ultra_persona` does not prove the source concerns Ultra. These passages are unreviewed, are not integrated into the factory and do not authorize training.
