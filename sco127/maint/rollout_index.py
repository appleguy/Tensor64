import json, sys, collections
p = sys.argv[1]
since = sys.argv[2] if len(sys.argv) > 2 else ""
n = bad = 0
types = collections.Counter()
rows = []
with open(p, "rb") as f:
    for i, line in enumerate(f):
        try:
            r = json.loads(line)
        except Exception:
            bad += 1
            continue
        n += 1
        ts = r.get("timestamp", "")
        pl = r.get("payload", {}) or {}
        t = r.get("type", "?")
        st = pl.get("type", "") if isinstance(pl, dict) else ""
        types[(t, st)] += 1
        if ts >= since:
            rows.append((i, ts, t, st, pl))
print("records", n, "bad", bad)
for k, v in types.most_common(14):
    print(v, k)
print("rows since", since, len(rows))
for i, ts, t, st, pl in rows[:int(sys.argv[3]) if len(sys.argv) > 3 else 40]:
    name = pl.get("name") or pl.get("tool") or ""
    brief = ""
    if st in ("message", "agent_message", "user_message"):
        c = pl.get("content") or pl.get("message") or ""
        brief = (json.dumps(c)[:220])
    elif st in ("function_call", "custom_tool_call"):
        brief = (str(pl.get("arguments") or pl.get("input"))[:220])
    print(i, ts, t, st, name, brief)
