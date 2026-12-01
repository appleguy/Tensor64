import json, sys, re
p = sys.argv[1]; since = sys.argv[2]
turn = None; turns = []
with open(p, "rb") as f:
    for i, line in enumerate(f):
        r = json.loads(line); ts = r.get("timestamp", ""); pl = r.get("payload", {}) or {}
        t = pl.get("type", "")
        if t == "task_started":
            turn = {"start_idx": i, "start": ts, "first_user": None, "calls": 0, "end": None, "end_idx": None}
            turns.append(turn)
        elif t == "task_complete" and turn:
            turn["end"] = ts; turn["end_idx"] = i
        elif t == "message" and pl.get("role") == "user" and turn and turn["first_user"] is None:
            txt = "".join(c.get("text", "") for c in pl.get("content", []))
            turn["first_user"] = txt
        elif t in ("function_call", "custom_tool_call") and turn:
            turn["calls"] += 1
for k, t in enumerate(turns):
    if t["start"] >= since:
        fu = (t["first_user"] or "")
        m = re.search(r"(paperclip-[0-9a-f]{24}/attempt-\d+|attempt-\d{6}|SCO-\d+)", fu)
        print(k, t["start_idx"], t["end_idx"], t["start"], t["end"], "calls", t["calls"], "|", fu[:170].replace("\n", " "), "|", m.group(1) if m else "")
