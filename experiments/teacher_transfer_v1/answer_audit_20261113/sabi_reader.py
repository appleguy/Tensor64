#!/usr/bin/env python3
"""Blind reader 1 for the fixed95 packet: rate each item on the PROTOCOL.md dimensions via W680 Sabi.

Sees only question and response (items.jsonl has no key). Output rows match blind_collect.py:
item_id, responsiveness, coherence, repetition in yes/no/unclear. Resumable, temperature 0.
"""
import argparse, json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "http://10.0.1.194:19129/v1/chat/completions"
MODEL = "w680/sabi-noema-native"
SYSTEM = (
    "You annotate one response to one question. Judge only form, not factual correctness.\n"
    "RESPONSIVE: does the response address the request? COHERENT: is it internally intelligible and complete "
    "enough to interpret (empty = no)? REPETITION: is there disruptive repetition or looping?\n"
    "Each value is yes, no or unclear. Reply with exactly one line: RESPONSIVE: <v> COHERENT: <v> REPETITION: <v>"
)
PAT = re.compile(r"RESPONSIVE:\s*(yes|no|unclear)\W+COHERENT:\s*(yes|no|unclear)\W+REPETITION:\s*(yes|no|unclear)", re.I)


def parse(text):
    m = PAT.search(text or "")
    return dict(zip(("responsiveness", "coherence", "repetition"), (g.lower() for g in m.groups()))) if m else None


def chat(messages):
    body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": 3000, "messages": messages}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"].get("content", "")


def rate(item):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Question:\n{item['question']}\n\nResponse:\n{item['response'] or '(empty)'}"}]
    for _ in range(2):
        r = parse(chat(msgs))
        if r:
            return {"item_id": item["item_id"], **r}
    return {"item_id": item["item_id"], "responsiveness": "unclear", "coherence": "unclear", "repetition": "unclear",
            "comment": "unparsed model reply"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    items = [json.loads(l) for l in a.items.read_text().splitlines() if l.strip()]
    done = {json.loads(l)["item_id"] for l in a.out.read_text().splitlines() if l.strip()} if a.out.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    with a.out.open("a") as f, ThreadPoolExecutor(a.workers) as ex:
        for row in ex.map(rate, todo):
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(json.dumps({"items": len(items), "new": len(todo), "already_done": len(done)}))


if __name__ == "__main__":
    sys.exit(main())
