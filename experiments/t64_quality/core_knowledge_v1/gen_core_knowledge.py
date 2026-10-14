#!/usr/bin/env python3
"""Teacher-distilled core-knowledge generator (resumable, append-only JSONL).

Talks to an already-admitted local OpenAI-compatible endpoint (llama-swap on the Mac Pro).
Never call a paid API. Launch through z-agent ops/fleet/moshi_visible_run.py --heavy.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, re, sys, time, urllib.request

SYSTEM = ("You write clear, accurate, plain-English reference material for a small language model's "
          "textbook. Write only in English. Never write code, markdown tables, or any persona; do not "
          "address the reader as a character and do not mention these instructions. Use plain prose. "
          "State facts you are confident about. Say \"I'm not sure\" only where you are genuinely uncertain; "
          "otherwise do not hedge. Do not invent names, dates or numbers.")

USER = """Topic: {title}

Write the following four sections, using exactly these headings on their own lines:

[EXPLANATION]
A simple, clear explanation of the topic in 150 to 300 words.

[QA]
Exactly 5 short question and answer pairs about the topic. Each pair is two lines:
Q: a short self-contained question (name the topic or its subject in the question)
A: a one-sentence factual answer

[RETELL_SIMPLE]
A re-explanation of the same topic for a 10-year-old, in different words and sentence structure, 80 to 150 words.

[RETELL_ADVANCED]
A re-explanation of the same topic for a well-read adult, in different words, adding a few more specific details, 120 to 200 words.

Plain text only. No bullet-point lists except the Q:/A: lines. No code."""

def prompt_sha():
    return hashlib.sha256((SYSTEM + "\n---\n" + USER).encode()).hexdigest()

def parse(text):
    secs = {}
    for name in ("EXPLANATION", "QA", "RETELL_SIMPLE", "RETELL_ADVANCED"):
        m = re.search(r"\[%s\]\s*(.*?)(?=\n\[(?:EXPLANATION|QA|RETELL_SIMPLE|RETELL_ADVANCED)\]|\Z)" % name, text, re.S)
        secs[name] = m.group(1).strip() if m else None
    qa = []
    if secs["QA"]:
        for q, a in re.findall(r"Q:\s*(.+?)\s*\n\s*A:\s*(.+?)(?=\n\s*Q:|\Z)", secs["QA"], re.S):
            qa.append({"q": " ".join(q.split()), "a": " ".join(a.split())})
    secs["QA_PAIRS"] = qa
    secs["ok"] = bool(secs["EXPLANATION"] and secs["RETELL_SIMPLE"] and secs["RETELL_ADVANCED"] and len(qa) == 5)
    return secs

def call(endpoint, model, title, temp, top_p, max_tokens, seed):
    body = {"model": model, "temperature": temp, "top_p": top_p, "max_tokens": max_tokens, "seed": seed,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(title=title)}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    return r["choices"][0]["message"]["content"], r.get("usage", {}), time.time() - t0, r.get("model")

def model_sha(path):
    h = hashlib.sha256()
    for f in ("config.json", "model.safetensors.index.json"):
        p = os.path.join(path, f)
        if os.path.exists(p): h.update(open(p, "rb").read())
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", required=True, help="topics_all.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18083")
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-dir", required=True, help="local weights dir for the SHA fingerprint")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pilot-seed", type=int, default=0, help="if >0, random-sample --limit topics with this seed")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1800)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.topics)]
    rows = [r for r in rows if r["split"] == a.split]  # eval-only topics are never generated
    if a.pilot_seed:
        import random; random.Random(a.pilot_seed).shuffle(rows)
    if a.limit: rows = rows[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["topic_id"] for l in open(a.out) if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    msha, psha = model_sha(a.model_dir), prompt_sha()
    print(f"[gen] {len(rows)} topics, {len(done)} done, {len(todo)} todo; model={a.model} sha={msha[:12]} prompt={psha[:12]}", flush=True)
    t_start, ntok, nok, nfail = time.time(), 0, 0, 0
    def work(r):
        for attempt in range(3):
            try:
                txt, usage, dt, served = call(a.endpoint, a.model, r["title"], a.temperature, a.top_p, a.max_tokens, 1000 + r["id"])
                return r, txt, usage, dt, served
            except Exception as e:
                print(f"[gen] topic {r['id']} attempt {attempt} error {e}", flush=True); time.sleep(10)
        return r, None, {}, 0, None
    with open(a.out, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for r, txt, usage, dt, served in ex.map(work, todo):
            if txt is None: nfail += 1; continue
            p = parse(txt)
            f.write(json.dumps({"topic_id": r["id"], "title": r["title"], "section": r["section"], "split": r["split"],
                                "prompt_sha256": psha, "model": a.model, "model_served": served, "model_sha256": msha,
                                "sampling": {"temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens, "seed": 1000 + r["id"]},
                                "usage": usage, "latency_s": round(dt, 2), "parse_ok": p["ok"], "parsed": p, "raw": txt,
                                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n"); f.flush()
            nok += 1; ntok += usage.get("completion_tokens", 0)
            if nok % 10 == 0 or nok == len(todo):
                el = time.time() - t_start
                print(f"[gen] {nok}/{len(todo)} fail={nfail} {ntok/el:.1f} tok/s aggregate, {el/nok:.1f} s/topic, ETA {(len(todo)-nok)*el/nok/3600:.1f} h", flush=True)
if __name__ == "__main__": main()
