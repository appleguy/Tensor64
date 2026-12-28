"""Remove either complete sentence from the forward held set, without rewording."""

import json
import sys

from sentence_review import CUE, sentences


def variants(rows):
    if len(rows) != 64:
        raise ValueError("Supply only the forward binding panel")
    seen = set()
    for i, r in enumerate(rows):
        options, question = sentences(r["prompt"])
        if (r["context"], r["subject"], r["swap"]) != (i//4, i//2 % 2, i % 2):
            raise ValueError("Wrong panel order")
        for keep, line in enumerate(options):
            answerable = keep == r["subject"]
            if (r["answer"] in line) != answerable or (r["foil"] in line) == answerable:
                raise ValueError("The supplied sentence must contain exactly one key")
            prompt = CUE + line + " " + question + "\nAnswer:"
            if prompt in seen:
                raise ValueError("Duplicate one-sentence prompt")
            seen.add(prompt)
            yield dict(r, id=f"keep-{keep}-" + r["id"], prompt=prompt, keep=keep,
                       answer=r["answer"] if answerable else None,
                       visible=r["answer"] if answerable else r["foil"])


if __name__ == "__main__":
    for item in variants([json.loads(s) for s in sys.stdin]):
        print(json.dumps(item, ensure_ascii=False, separators=(",", ":")))

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
