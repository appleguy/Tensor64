#!/usr/bin/env python3
"""Blind correctness judge for the 128-prompt screen, run against the W680 Sabi endpoint.

Input: blind bundle JSONL from screen_scoring_harness.create_blind_bundle, each row with blind_id,
prompt, source_passage and the extracted final answer in `answer`. The judge never sees teacher ids
(the unblinding key is a separate file). Output: one JSONL row per blind_id with a 0/1/2 rating
(0 wrong or unsupported, 1 partly correct, 2 correct and grounded), temperature 0, resumable.
"""
import argparse, json, re, sys, urllib.request
from pathlib import Path

URL = "http://10.0.1.194:19129/v1/chat/completions"
MODEL = "w680/sabi-noema-native"
RUBRIC = (
    "You grade one answer to one question. Use only the source passage as truth when given.\n"
    "Rating 2: the answer is correct and supported by the passage (or, with no passage, plainly true).\n"
    "Rating 1: partly correct, incomplete, or correct but with an unsupported addition.\n"
    "Rating 0: wrong, contradicts the passage, unsupported, empty, or off topic.\n"
    "Reply with exactly one line: RATING: <0|1|2>"
)


def build_messages(row: dict) -> list:
    passage = row.get("source_passage") or "(none)"
    user = (f"Source passage:\n{passage}\n\nQuestion:\n{row['prompt']}\n\nAnswer to grade:\n{row['answer']}")
    return [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}]


def parse_rating(text: str):
    m = re.search(r"RATING:\s*([012])\b", text or "")
    return int(m.group(1)) if m else None


def http_chat(messages: list, url: str = URL, model: str = MODEL, timeout: int = 300) -> str:
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 3000, "messages": messages}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"].get("content", "")


def judge(rows: list, out: Path, chat=http_chat) -> dict:
    done = {}
    if out.exists():
        done = {json.loads(l)["blind_id"]: 1 for l in out.read_text().splitlines() if l.strip()}
    n_new = n_bad = 0
    with out.open("a") as f:
        for row in rows:
            bid = row["blind_id"]
            if bid in done:
                continue
            raw = chat(build_messages(row))
            rating = parse_rating(raw)
            n_bad += rating is None
            f.write(json.dumps({"blind_id": bid, "rating": rating, "raw": raw}) + "\n")
            f.flush()
            n_new += 1
    return {"judged": n_new, "unparsed": n_bad, "already_done": len(done)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.blind.read_text().splitlines() if l.strip()]
    print(json.dumps(judge(rows, a.out)))


if __name__ == "__main__":
    sys.exit(main())
