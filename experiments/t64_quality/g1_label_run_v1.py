#!/usr/bin/env python3
"""Run the labeling rubric (docs/research_notes/2026-10-18_label_rubric_v1.md) over an excerpt JSONL via the llama-swap gateway.
<=3 parallel requests (gateway concurrencyLimit). Usage: g1_label_run_v1.py IN.jsonl OUT.jsonl [--limit N] [--model M]
Resumable (skips keys already in OUT). Logs per-request latency and token usage."""
import argparse, concurrent.futures as cf, json, re, time, urllib.request
from pathlib import Path
URL = "http://127.0.0.1:18083/v1/chat/completions"
SYS = open(Path(__file__).resolve().parents[2] / "docs/research_notes/2026-10-18_label_rubric_v1.md").read().split("System prompt:\n")[1].split("\n\nPilot plan")[0]
def call(model, text, url=URL):
    body = {"model": model, "temperature": 0, "max_tokens": 80, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "Excerpt:\n\"\"\"\n" + text + "\n\"\"\"\nJSON:"}], "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    return r, time.time() - t
def parse(s):
    m = re.search(r"\{.*?\}", s, re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inp", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--url", default=URL); ap.add_argument("--model", default="mtplx-flash-next-optimized-quality")
    a = ap.parse_args(); done = set()
    if a.out.exists(): done = {json.loads(l)["key"] for l in a.out.open()}
    rows = [json.loads(l) for l in a.inp.open()]; rows = [r for r in rows if r["key"] not in done]
    if a.limit: rows = rows[:a.limit]
    def one(r):
        try:
            resp, dt = call(a.model, r["text"], a.url); c = resp["choices"][0]["message"]["content"]; u = resp.get("usage", {})
            return {"key": r["key"], "raw": c, "label": parse(c), "latency_s": round(dt, 2), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}
        except Exception as e: return {"key": r["key"], "error": str(e)[:200]}
    t0 = time.time(); n = 0
    with a.out.open("a") as f, cf.ThreadPoolExecutor(3) as ex:
        for res in ex.map(one, rows):
            f.write(json.dumps(res) + "\n"); f.flush(); n += 1
            if n % 20 == 0: print(n, round(time.time() - t0), "s", flush=True)
if __name__ == "__main__": main()
