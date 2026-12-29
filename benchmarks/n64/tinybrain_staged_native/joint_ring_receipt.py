"""Whole-token matched LIST sessions over fixed-slot bypass traffic."""
import re

try:
    from tinybrain_joint_attention_log import validate_attention
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    validate_attention = run_path(str(Path(__file__).with_name("joint_attention_receipt.py")))["validate_attention"]


FIELDS = ("i", "sessions", "posted", "ready", "pi", "use", "release", "bytes", "ahead",
          "wraps", "pi_pending", "setup", "publish", "wait", "close", "settle")
ROW = re.compile("RING" + "".join(f",{key}=([0-9]+)" for key in FIELDS))


def session_lengths(exp):
    """In ascending live expert order only an actual hit or fill closes a run."""
    for mask, pin in zip(exp["used"],exp["pin"],strict=True):
        jobs = 0
        for expert in range(24):
            bit = 1<<expert
            if not mask & bit:
                continue
            if not pin & bit:
                jobs += 28
            elif jobs:
                yield jobs
                jobs = 0
        if jobs:
            yield jobs


def validate(lines, *, physical=True, active=True):
    tag = "TBRW" if active else "TBRE"
    aux = "54425257"
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical or rows[:2] != [f"{tag},READY,aux={aux}",f"{tag},START,aux={aux}"]:
        raise ValueError(f"{tag} requires fresh AUX")
    start = next((j for j,r in enumerate(rows) if r.startswith(tag+",RING,")), -1)
    end = len(rows)-3
    if not 2 < start < end or not rows[start-1].startswith(tag+",ATPI,"):
        raise ValueError(f"{tag} needs RING after ATPI")
    result = validate_attention(rows[2:start]+rows[end:], physical=physical, active=True,
                                tag=tag, build=tag.lower()+"29", listed=True)
    phases = result["phases"][1:]
    if end-start != len(phases):
        raise ValueError(f"{tag} missing or extra RING phase")
    for p,row in zip(phases,rows[start:end]):
        m = ROW.fullmatch(row[5:]) if row.startswith(tag+",") else None
        if not m:
            raise ValueError(f"{tag} malformed RING")
        exp = p["resident_expert"]
        lengths = list(session_lengths(exp))
        n = sum(lengths)
        # Each expert has its own 28-action-group cursor. Only the first
        # packet of each group is requested at the point it is submitted.
        ahead = n-n//28 if active else 0
        wraps = sum((k-1)//64 for k in lengths)
        values = tuple(map(int,m.groups()))
        if (n != exp["bypass"] or values[:10] !=
                (p["i"],len(lengths),n,n,n,n,n,exp["bypass_bytes"],ahead,wraps)):
            raise ValueError(f"{tag} phase {p['i']} LIST demand or session mismatch")
        pending,setup,publish,wait,close,settle = values[10:]
        # A queued successor at the last HEAD sample is not a timed overlap.
        if pending > ahead:
            raise ValueError(f"{tag} phase {p['i']} impossible PI backlog")
        if ((not n and any(values[10:])) or (n and (
                min(setup,publish,wait)<=0 or not 234375*len(lengths)<=settle<=close or
                setup+publish+close>p["rail"]["select"] or wait>p["rail"]["sd"]))):
            raise ValueError(f"{tag} phase {p['i']} LIST accounting mismatch")
        p["ring"] = dict(zip(FIELDS,values),session_lengths=lengths)
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
