# Native likelihood evaluation with lm-evaluation-harness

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

This entry supports conditional likelihood. Generation and rolling
perplexity are outside its scope. It rejects a continuation longer than the
native context and a boundary that splits a native token. The fixed
answer-generation review uses its existing scorer.

Run the synthetic CPU check with
`python -B -m unittest experiments.test_native_lm_eval`. It uses real
harness requests and needs no dataset or model downloads.

Author · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
