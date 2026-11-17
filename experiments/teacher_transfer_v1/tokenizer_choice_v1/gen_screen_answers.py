#!/usr/bin/env python3
"""Generate teacher answers for the 128-prompt blind screen from a running llama-server (greedy).

Writes JSONL {prompt_id, teacher, raw, finish}; resumable. Thinking is requested off, and
screen_scoring_harness.extract_answer strips any <think> block downstream.
  gen_screen_answers.py --prompts blind_screen_128_prompts.jsonl --teacher qwen --port 19800 --out OUT
"""
import argparse, json, sys, urllib.request
from pathlib import Path


def chat(port, prompt, max_tokens):
    body = {"temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        c = json.load(r)["choices"][0]
    return c["message"].get("content") or "", c.get("finish_reason")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.prompts.read_text().splitlines() if l.strip()]
    done = {json.loads(l)["prompt_id"] for l in a.out.read_text().splitlines() if l.strip()} if a.out.exists() else set()
    with a.out.open("a") as f:
        for r in rows:
            if r["prompt_id"] in done:
                continue
            raw, fin = chat(a.port, r["prompt"], a.max_tokens)
            f.write(json.dumps({"prompt_id": r["prompt_id"], "teacher": a.teacher, "raw": raw, "finish": fin}) + "\n")
            f.flush()


if __name__ == "__main__":
    sys.exit(main())
