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

## Local cross-family author/critic cutover

The explicit v2 route `local-deepseek-author/glm-critic` binds
`local/deepseek-v4.1-flash` (author, `127.0.0.1:19359/v1`, wire model `deepseek`)
and `local/glm-5.3-flash` (critic, `127.0.0.1:18086/v1`, wire model `glm-5.3-flash`).
Use `factory plan --author-model local/deepseek-v4.1-flash --critic-model local/glm-5.3-flash`
for new local plans, then `factory run --invoker local` with the saved plan.
Calls contain one user message and no tools, system text, conversation history, or
reasoning content. Each receipt attests the route, endpoint, request hash and tool-free
isolation; the cross-process FIFO pool under qa-pilot limits DeepSeek to two concurrent
calls and GLM to one. Each request has a ten-minute timeout and a 4,096-token
output ceiling, avoiding unbounded server-side generation. HTTP 5xx and connection
refused retry up to three additional times, then persist a terminal local hold.

The Sabi option is `local-sabi-author/glm-critic`, binding `local/w680-sabi-noema`
(Qwen family, W680 10.0.0.101:19129/v1, wire model `w680/sabi-noema-native`)
to the same GLM critic. Its two concurrent author slots are separate from
DeepSeek's pool, and the initial 12,288 output-token limit increases once to
16,384 only when a completed reply has empty message.content and
finish_reason=length. Reasoning content is never used as the answer.
Each receipt records serving and queue latencies independently; the critic
queue has no total waiting deadline, only a per-request 10-minute timeout.

To continue a historical Luna/Terra shard without rewriting its immutable plan SHA
or previously completed receipts, run the same partition with `--invoker local
--route-plan local-deepseek-author/glm-critic`. Its `route-transition.json` is immutable
and plan-bound. Previously completed units stay completed; any unfinished legacy unit
is held without replay. Future units carry `cross-family` call receipts but retain the
original cursor file and plan partition. A saved local response can be resumed after
a process crash. The shard launcher selects this mode from the exact content of
`qa-pilot/shard1-local-route`. A later Sabi transition is preserved separately
in `route-transition-sabi.json`, without replacing the original DeepSeek
transition record. A partially authored DeepSeek unit is held before any
Sabi call; it is never remixed or replayed.

The frozen `compile_p2_qa_v1` and `qualify_p2_qa_v1` remain for historical
same-family runs. The local factory's `ops/qa_local_native.py compile|qualify`
recompiles mixed historical and local units, independently binds each local HTTP
request to its receipt, and runs the **same unchanged** leakage and rights builders.
Cross-family results are labelled as such. Qualification is not automatic training
admission. Do not bypass or rewrite unknown-effect NAR intents.

## Evaluation-only correctness authoring

`qa-panel prepare` verifies the four pinned P1 EVAL plans, writes immutable
`requests.jsonl` (one exact source-window prompt per document), and filters the
48 deterministic `PERSONA.md`-based persona/greeting candidates against the
lockbox and each other. It never invokes a model or changes the training Forge
path. `--out` must be a new directory under Tensor64-Private. Its template is
`prompts/panel_author_prompt.md`; the prompt is not the training QA template.

`qa-panel validate --prepared <dir> --plans <partitions> --template <file>
--persona <PERSONA.md> --lockbox <lockbox.jsonl> --responses <jsonl> --out
<new-dir>` verifies every prepared request against the bound P1 view and template.
The response JSONL has `{ "id": "<source id>", "response": {"pairs": [...]} }`
(one row per completed source); `response` may instead be the raw JSON string.
It writes `candidates.jsonl` and `drops.jsonl`. Exact normalized token sequences
and token-set Jaccard >= 0.8 for strings of at least five words are duplicate
matches; shorter strings also match at one normalized-character edit when 6–40 runes long. Evidence-substring checking does
not prove entailment: mechanically accepted candidates are **not** a verified
final panel. Independent review and training/lockbox disjointness checks remain
necessary. Missing responses are reported, not fabricated; story continuations
are not generated. There is no model-launch subcommand in this path.

For the audited correctness run, `qa-panel-author` revalidates all 240 original
P1 plans, the exact template and request bytes before dispatching through the
shared four-slot Sabi pool. Intent files without completed receipts are held,
not replayed. `qa-panel-collect` converts completed receipts into unreviewed
open-book candidates: it checks raw verbatim evidence, strips recognized
navigation lines, retains only sentence-aligned contexts of at most 120 words,
and applies deterministic screening. Its user text must be wrapped with the
native controls from `experiments/g2b_sft_design/templates.py` at inference.
`qa-panel-review` independently checks each factual candidate through the
shared DeepSeek critic pool; missing, malformed and unknown-effect reviews stay
held. These programs do not freeze a panel or claim that a model verdict proves
entailment. A final exact/near lockbox screen and reviewed assembly are required.
