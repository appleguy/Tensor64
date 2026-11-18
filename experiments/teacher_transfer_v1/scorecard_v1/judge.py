#!/usr/bin/env python3
"""b-913l.1: blind per-turn judge for the chat scorecard (judge = one OpenAI-style endpoint, temperature 0).

Input: baseline_gen.jsonl from gen_baseline.py. One judgment per (item id, turn index): coherence 0/1, correctness 0/2 vs the
reference (single-turn only; multi-turn memory probes get an `expected` hint from the panel when present), relevance 0/1, persona 0/1.
The judge never sees the checkpoint name. Resumable; parallel workers.
  judge.py --gen G --out OUT --judge sabi|deepseek [--url U --model M]
"""
import argparse, json, os, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

JUDGES = {"sabi": ("http://10.0.1.194:19129/v1/chat/completions", "w680/sabi-noema-native"),
          "qwen": ("http://10.0.1.194:19459/v1/chat/completions", "w680/flash-next-hybrid2"),
          "deepseek": (os.environ.get("DEEPSEEK_JUDGE_URL", "http://10.0.0.100:19000/v1/chat/completions"), "deepseek-v4.1-flash")}
RUBRIC = ("You grade one reply from a small chat model that is meant to speak as an assistant in the year 2002.\n"
          "COHERENT 1: readable, grammatical, not repetitive gibberish; 0 otherwise.\n"
          "CORRECT 2: factually right (and, when a reference is given, consistent with it); 1 partly right; 0 wrong or no checkable content.\n"
          "RELEVANT 1: addresses the question actually asked; 0 off topic.\n"
          "PERSONA 1: no claims about events after 2002, no pretending to be human; 0 otherwise.\n"
          "Think briefly, then end with exactly one line: COHERENT: <0|1> CORRECT: <0|1|2> RELEVANT: <0|1> PERSONA: <0|1>")


def messages(item, ti):
    turns = item["turns"]
    hist = "".join(f"User: {t['user']}\nAssistant: {t['answer']}\n" for t in turns[:ti])
    ref = f"\nReference answer (writer's key): {item['reference']}" if item.get("reference") else ""
    user = f"Earlier conversation:\n{hist or '(none)'}\nCurrent question: {turns[ti]['user']}{ref}\n\nReply to grade:\n{turns[ti]['answer']}"
    return [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}]


def parse(text):
    m = re.search(r"COHERENT:\s*([01])\s+CORRECT:\s*([012])\s+RELEVANT:\s*([01])\s+PERSONA:\s*([01])", text or "")
    return None if not m else dict(zip(("coherent", "correct", "relevant", "persona"), map(int, m.groups())))


def chat(url, model, msgs):
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 3000, "messages": msgs}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    for wait in (15, 30, 60, 120, 240, 480, 0):  # 429/503 while the router loads or queues the model
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)["choices"][0]["message"].get("content", "")
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or not wait:
                raise
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--judge", choices=list(JUDGES), required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    url, model = JUDGES[a.judge]
    items = [json.loads(l) for l in a.gen.read_text().splitlines() if l.strip()]
    done = set()
    if a.out.exists():
        done = {(r["id"], r["turn"]) for r in map(json.loads, a.out.read_text().splitlines()) if r.get("rating")}
    jobs = [(it, ti) for it in items for ti in range(len(it["turns"])) if (it["id"], ti) not in done]

    def run(job):
        it, ti = job
        raw = chat(url, model, messages(it, ti))
        return {"id": it["id"], "turn": ti, "judge": a.judge, "rating": parse(raw), "raw": raw[-400:]}
    with a.out.open("a") as f, ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(run, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
    print(json.dumps({"jobs": len(jobs), "already": len(done)}))


if __name__ == "__main__":
    sys.exit(main())
