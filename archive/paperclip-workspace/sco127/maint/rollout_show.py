import json, sys
p, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
maxc = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
with open(p, "rb") as f:
    for i, line in enumerate(f):
        if i < lo: continue
        if i > hi: break
        r = json.loads(line)
        pl = r.get("payload", {}) or {}
        st = pl.get("type", "")
        if st in ("message",):
            for c in pl.get("content", []):
                print(f"[{i}] {r['timestamp']} {pl.get('role')} {c.get('type')}:\n{c.get('text','')[:maxc]}\n")
        elif st == "function_call":
            print(f"[{i}] {r['timestamp']} CALL {pl.get('name')} {str(pl.get('arguments'))[:maxc]}\n")
        elif st == "function_call_output":
            out = pl.get("output")
            s = json.dumps(out) if not isinstance(out, str) else out
            print(f"[{i}] {r['timestamp']} OUT {s[:maxc]}\n")
