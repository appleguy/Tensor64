# Native likelihood evaluation with lm-evaluation-harness

These are PC evaluations at the saved model's context size. Keep other
context sizes, including 512, PC only. A native reply cap counts **new**
tokens. For a [console handoff](../workflow/console_pack.md), the formatted
prompt and the complete generation share **128 tokens total**. For example,
an 89-token prompt leaves 39 tokens including any stop, even if the PC
scorer allows 40. The final prediction still counts when it is never fed
back to the model. An answer cut short by the budget is incomplete.

Use the isolated evaluator environment with `lm_eval==0.4.12`, PyTorch,
`tokenizers`, the existing trainer dependencies, and `zhash` on PATH. From
`trainer_longrun_qk/pkg-launch`, use the stock Python interface:

```python
from lm_eval import simple_evaluate

from experiments.native_lm_eval import NativeLM

model = NativeLM.from_export(
    arm_dir="path/to/arm",
    l1="path/to/frozen/work/trainer_core/l1",
    export="path/to/export/model.pt",
    tokenizer="path/to/tokenizer.json",
    device="cuda",
)
result = simple_evaluate(model=model, tasks=["arc_easy", "hellaswag"], num_fewshot=0)
```

Run each export in a fresh process with its own frozen sources and resolved
arm. The loader verifies the export's arm binding, the pinned trainer
sources and the native tokenizer, and loads model weights strictly. Keep the
harness version, task versions, export digest, and precision with any
results. Use the default uncached scoring or a separate response cache for
each export. Each request scores the continuation under causal attention,
with no chat template and no extra start token except for empty context.
Scores sum FP32 token log probabilities from the native forward (BF16
autocast on CUDA). The harness supplies prompts and owns all metrics,
including length-normalized multiple-choice accuracy.

The harness entry supports conditional likelihood. It rejects continuations
longer than the native context and boundaries that split a native token.
Harness `generate_until` and rolling perplexity are unsupported. Keep the
existing answer-generation scorer for Compass.

## Matched S1 tokenizers

Use the same `from_export` call with each arm's own `tokenizer.json`. The
resolved recipe selects the exact map pinned in `n1data.matched.VOCABS`.

| Map | Assigned IDs | Tied rows | PAD | BOS | EOS | LF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `klm4k` | 4,100 | 4,160 | 0 | 1 | 2 | 201 |
| `pyra16k` | 16,384 | 16,384 | 0 | none | 1 | 206 |

Call `model.first_line(prompts, cap=40)` with plain, nonempty strings. Each
result gives `text`, the pre-terminal `tokens`, the actual terminal ID in
`stop` (or `None`), and `reason` (`eos`, `lf` or `cap`). Use the reason for
stop classification and check for a nonempty answer separately. A piece can
contain both text and LF. For example KLM 917 contributes a period before the
newline. Keep the period in `text` and 917 in `stop`. Include the terminal
piece when counting generated pieces. Special text such as role markers stays
visible. No prompt template or BOS is added.

For a fresh matched arm use the S1 recipe as the base, `env={}`,
`parent_step=null`, `micro_rows=32`, `looks=[256,8192]`, `stop=8192`, and
`matched` with the shared absolute `path`, `manifest_sha256` and arm-specific
`tokenizer`. Both arms use the same ordered text. The first 524,288 rows are
consumed, with 64 additional rows reserved for the next-batch digest. Only an
extension uses these rows at update 8,193. Its recipe uses the same arm's
saved stage as `parent_stage`, `parent_step=8192`, `looks=[8192,32768]`,
`stop=32768`, `env={}`, the existing review plan with the pinned parent
export, and a new `matched` shard starting at row 524,352 linked by
`prefix_sha256`. It inherits the microbatch and WSD schedule.

The first save at 256 doubles as the clean KLM control for a separate
same-map student. Training resumes at update 257. For an 8,192-step export,
`python -m experiments.matched_score` takes `--arm`, `--stage`, `--l1`,
`--tokenizer` (use `-` for a byte stream) and `--out`. Use `--panels` and
`--compass` together for both English forms alongside held bits per byte.
The English run logs wall seconds for the last seven batches of 16 fixed
continuations, excluding tokenization. The first batch warms up the model and
still counts toward the score. The adapter returns CPU scalars after each
batch. See [PyTorch timing guidance](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html).
Separate panel times include tokenization and greedy decoding, with different
reply lengths. These are host measurements. Timings stay out of score files.
Use `--arc-only` separately for the full zero-shot
[ARC Easy](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.12/lm_eval/tasks/arc/arc_easy.yaml)
and [Challenge](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.12/lm_eval/tasks/arc/arc_challenge.yaml)
panels, batch 16. This produces `full.json` with the ordered samples and
the scored arm identity in `tensor64`. Accuracy normalized by the harness
uses the number of characters in the choice. Keep it separate from bits per byte.

Run the synthetic CPU check with
`python -B -m unittest experiments.test_native_lm_eval`. It uses real
harness requests and needs no dataset or model downloads.

Author · Codex GPT-6 · tensor64-training-lead · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.38.5 / .49
