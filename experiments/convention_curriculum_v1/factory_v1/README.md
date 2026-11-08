# Curriculum factory v1

The existing Forge-backed factory can **plan** explicitly bound routes; it cannot currently execute model calls. For example:

```
factory inspect --units 4 --author-model codex/gpt-6-luna --critic-model native-fleet/qwen@qwen3.8-27b-3090
factory plan --units 4 --author-model codex/gpt-6-luna --critic-model native-fleet/qwen@qwen3.8-27b-3090 --out <new-private-plan>
factory run --plan-file <private-plan> --out-root <private-run-dir>
```

The inverse Qwen/GPT route is also configurable. These identities and their distinct model families are recognized in the existing routeq catalog; recognition is **not** live admission or model availability; the Qwen selector binds the catalog route to the named model, which a future adapter must verify against the actual deployment. No Claude/Sonnet, unknown model or same-family critic is permitted. Plans bind model identity, family and unit route under schema v2; run uses the saved binding and rejects CLI overrides. Cursors and reports bind the plan SHA. Historical v1 Luna/Sonnet plans and receipts remain unchanged but cannot be executed under this policy. A future live adapter must additionally bind the resolved deployment identity and verify capacity.

There is no qualified NAR `ModelInvoker` configured in the CLI. The NAR request contract's fresh-context and tools-disabled booleans are requirements, not provider controls. Standalone Codex has no provider-level built-in-tools disable surface. Even if an invoker is supplied, authoring is held until P2 TRAIN membership and independently screened source/manifest receipts can be verified. `ready` in a plan means legacy source-count capacity only, not authoring readiness. Source approval and the old credited registry do not establish P2 TRAIN membership. No model invocation is made by planning or tests.

The factory's smoke export is provisional text counting, not native EOS serialization or training admission. `compile_qa_diagnostic_v1.py` separately compiles the old T-39 pending pairs using the candidate tokenizer and G2-B assistant masks and EOS. Its output is explicitly unreviewed and not for training; the old sources have not been established as P2 TRAIN members. There is no admitted Q&A replay or production receipt here. The frozen checker, source registry, roles and rights are not modified.
