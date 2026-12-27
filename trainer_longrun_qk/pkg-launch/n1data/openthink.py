"""One-pass English replies from a screened OpenThink default-schema JSONL."""
from collections import Counter
import json

import numpy as np

from . import CONTEXT


ENGLISH = {"everyday-logic", "deduction", "cause-effect", "reading-inference"}


def examples(source, tokenizer, seed):
    """Select complete responses by example count. Never crop a question or a trace."""
    tokenizer.no_padding()
    tokenizer.no_truncation()

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    excluded, unavailable = Counter(), Counter()
    answers, traces, seen = [], {}, set()
    answer_targets = []
    for line in source:
        row = json.loads(line)
        if row["category"] not in ENGLISH:
            excluded["category"] += 1
            continue
        question, answer, trace = (row[key].strip() for key in ("question", "answer", "trace"))
        if row["agree"] is not True or not question or not answer:
            excluded["invalid_answer"] += 1
            continue
        if "\nAnswer:" in question or "\nQuestion:" in answer:
            excluded["role_marker"] += 1
            continue
        key = " ".join(question.casefold().split())
        if key in seen:
            excluded["duplicate_question"] += 1
            continue
        prompt = encode(f"Question: {question}\nAnswer:")
        reply = encode(" " + answer) + [0]
        if len(prompt) + len(reply) > CONTEXT:
            excluded["answer_too_long"] += 1
            continue
        seen.add(key)
        i = len(answers)
        answers.append(prompt + reply)
        answer_targets.append(len(reply))
        reasoning, _, final = trace.rpartition("Final answer:")
        if not reasoning.strip() or not final.strip() or "\nQuestion:" in trace:
            unavailable["incomplete_or_role_marker"] += 1
            continue
        full = encode(" " + trace) + [0]
        if len(prompt) + len(full) > CONTEXT:
            unavailable["trace_too_long"] += 1
            continue
        traces[i] = (prompt + full, len(full))

    n = len(answers)
    if not n:
        raise ValueError("No complete English OpenThink replies fit")
    # Round 2% to the nearest whole example. Insufficient fitting traces
    # reduce the realized share, never the number of distinct questions.
    requested = (n + 25) // 50
    chosen = np.random.default_rng(seed).permutation(list(traces))[:requested]
    trace_targets = 0
    for i in chosen:
        answers[i], count = traces[i]
        trace_targets += count
        answer_targets[i] = 0
    concise_targets = sum(answer_targets)
    return answers, dict(seed=seed, input_records=n + sum(excluded.values()), excluded=dict(excluded),
        unavailable_traces=dict(unavailable), requested_traces=requested, eligible_traces=len(traces),
        concise_examples=n - len(chosen), trace_examples=len(chosen), trace_share=len(chosen) / n,
        concise_targets=concise_targets, trace_targets=trace_targets,
        trace_target_share=trace_targets / (concise_targets + trace_targets))
