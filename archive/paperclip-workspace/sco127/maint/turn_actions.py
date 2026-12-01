import json, sys
p, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
outc = int(sys.argv[4]) if len(sys.argv) > 4 else 200
rows = []
pending = {}
with open(p, "rb") as f:
    for i, line in enumerate(f):
        if i < lo: continue
        if i > hi: break
        r = json.loads(line); pl = r.get("payload", {}) or {}; t = pl.get("type", ""); ts = r["timestamp"]
        if t == "function_call":
            a = pl.get("arguments")
            try: a = json.loads(a) if isinstance(a, str) else a
            except Exception: pass
            code = a.get("code") if isinstance(a, dict) else a
            title = a.get("title") if isinstance(a, dict) else ""
            rows.append({"i": i, "ts": ts, "kind": "call", "name": pl.get("name"), "title": title, "code": str(code), "call_id": pl.get("call_id")})
        elif t == "function_call_output":
            out = pl.get("output")
            txt = "".join(c.get("text", "") for c in out) if isinstance(out, list) else str(out)
            rows.append({"i": i, "ts": ts, "kind": "out", "text": txt, "call_id": pl.get("call_id")})
        elif t == "message" and pl.get("role") == "assistant":
            txt = "".join(c.get("text", "") for c in pl.get("content", []))
            rows.append({"i": i, "ts": ts, "kind": "assistant", "text": txt})
json.dump(rows, open(sys.argv[5], "w"), indent=1) if len(sys.argv) > 5 else None
for r in rows:
    if r["kind"] == "call":
        print(f"[{r['i']}] {r['ts'][11:23]} CALL {r['name']} title={r['title']!r}\n      code={r['code'][:400]}")
    elif r["kind"] == "out":
        t = r["text"].replace("\n", " ⏎ ")
        # skip the Wall time header
        print(f"[{r['i']}] {r['ts'][11:23]}   OUT({len(r['text'])}) {t[:outc]}")
    else:
        print(f"[{r['i']}] {r['ts'][11:23]} ASSISTANT: {r['text'][:900]}")
