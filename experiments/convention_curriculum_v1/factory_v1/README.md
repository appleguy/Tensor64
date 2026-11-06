# Curriculum factory v1

This Go module builds source-bound, paired concept plans on top of the existing Forge and contract v1 files. Each unit carries embedded source text, its source hash and rights class, allocates four neutral plus four Ultra drafts, and alternates Luna→Sonnet and Sonnet→Luna routes. The checker pin remains frozen.

`factory inspect` reports available source capacity. `factory plan --units 4 --out <private-path>` saves the lead-approved smoke plan without overwriting an existing file. The saved plan selects two paired units per route.

`factory run --plan-file <private-plan> --out-root <private-run-dir>` verifies the frozen contract and the explicitly supplied provisional tokenizer before beginning the run. The approved smoke settings are the T-50 candidate `8db1fa4a`, EOS id 1, `--encode-special-tokens=true`, and label `PROVISIONAL-TOKENIZER`. Provisional text rows are not admitted to the frozen ledger and must be rebound to the final T-50 SHA before freeze.

Model work is available only through an authorized Paperclip NAR `ModelInvoker`. This module contains no `codex`, `claude`, or other model CLI launcher. Each request declares a fresh context with tools disabled; critic prompts contain source material and candidate records, never author reasoning. A host adapter must supply and honor those NAR controls. When it is absent, `factory run` writes a report with `blocked_no_nar_invoker` and exits before any model call. The current command-line entry point does not provide such an adapter, so it cannot execute the pilot by itself.

The current export path can count text with Forge's selected tokenizer but does not perform native role/EOS serialization. It records the requested EOS and special-token policy for later compilation; those values are not proof that a native training sequence was compiled. `audit-batch` remains unrun for provisional outputs because the frozen checker expects its existing tokenizer pin. Persona lint is run per exported assistant message when an NAR-backed run reaches qualification.

The implementation does not update the accepted ledger or deficit matrix. Role contamination checks, the SCO-524 R1 dev suite, and lockbox-role comparison are not wired into this partial path; lockbox content remains unopened. The full 320-draft pilot, subscription usage, native-position counts, and yield comparison have not been measured. No model calls are made by tests or preflight.

The burst pacer reads its local config, state and latest fresh tick before each uncompleted unit. A closed/stale gate or a shed Luna lane holds the run. Per-route cursors and plan-bound reports allow completed units to be skipped on resume; interrupted unknown model-call effects are not replayed.
