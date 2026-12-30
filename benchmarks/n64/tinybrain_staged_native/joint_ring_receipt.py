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
PI_FIELDS = ("i", "slot0", "slot1", "early", "busy_use", "busy_release", "busy_join",
             "span", "wait", "ready_before_use")
PI_ROW = re.compile("RPI" + "".join(f",{key}=([0-9]+)" for key in PI_FIELDS))


def session_lengths(exp):
    """In ascending live expert order only an actual hit or fill closes a run."""
    prefixes = exp.get("prefix", [0]*len(exp["used"]))
    for mask, pin, prefix in zip(exp["used"], exp["pin"], prefixes, strict=True):
        jobs = 0
        for expert in range(24):
            bit = 1<<expert
            if not mask & bit:
                continue
            if not pin & bit:
                jobs += 28
            else:
                if jobs:
                    yield jobs
                jobs = 12 if prefix & bit else 0
        if jobs:
            yield jobs


def validate(lines, *, physical=True, active=True):
    return _validate(lines, physical, "TBRW" if active else "TBRE", "54425257", active)


def validate_pi(lines, *, physical=True, active=True):
    """Both PI arms post rolling SD. Only TBR1 may issue during the prior use."""
    return _validate(lines, physical, "TBR1" if active else "TBR0", "54425250", True, active)


def _validate(lines, physical, tag, aux, rolling, early_pi=None, *, continuous=False,
              landings=2, attention_handoffs=(), prompt=23, tiles=(), placement_pin=None,
              suffix_early=None, dense_early=True, transition=False, head_only=False, decision_cap=None,
              serial_head=False):
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical or rows[:2] != [f"{tag},READY,aux={aux}",f"{tag},START,aux={aux}"]:
        raise ValueError(f"{tag} requires fresh AUX")
    start = next((j for j,r in enumerate(rows) if r.startswith(tag+",RING,")), -1)
    end = len(rows)-3
    if not 2 < start < end or not rows[start-1].startswith(tag+",ATPI,"):
        raise ValueError(f"{tag} needs RING after ATPI")
    result = validate_attention(rows[2:start]+rows[end:], physical=physical,
                                active=dense_early and not transition,
                                head_early=(dense_early or head_only) and not serial_head, transition=transition,
                                head_grants=2 if head_only else landings,
                                tag=tag, build=tag.lower()+"29", listed=True, landings=landings,
                                attention_handoffs=attention_handoffs, prompt=prompt, tiles=tiles,
                                placement_pin=placement_pin, decision_cap=decision_cap)
    phases = result["phases"][1:]
    stride = 1 if early_pi is None else 2
    if end-start != stride*len(phases):
        raise ValueError(f"{tag} missing or extra RING phase")
    for p,j in zip(phases,range(start,end,stride),strict=True):
        row = rows[j]
        m = ROW.fullmatch(row[5:]) if row.startswith(tag+",") else None
        if not m:
            raise ValueError(f"{tag} malformed RING")
        exp = p["resident_expert"]
        # Continuous readers account for the one open, wrap and close in
        # SESSION. Their RING rows still witness every bypass operation.
        lengths = [] if continuous else list(session_lengths(exp))
        n = exp["bypass"] if continuous else sum(lengths)
        # Warm hits can submit the suffix while projecting their resident
        # prefix. Cold fills join the gate before posting the suffix.
        prefixes = exp.get("prefix", [0]*len(exp["used"]))
        groups = sum(((used & ~pin) | (fill & prefix)).bit_count()
                     for used, pin, fill, prefix in
                     zip(exp["used"], exp["pin"], exp["fill"], prefixes, strict=True))
        # The probe posts only the second SD packet of each bypass group
        # early. Every PI in the group still consumes the primary landing.
        ahead = n-groups if rolling else 0
        if transition:
            ahead = groups
        wraps = sum((k-1)//64 for k in lengths)
        values = tuple(map(int,m.groups()))
        if (n != exp["bypass"] or values[:10] !=
                (p["i"],len(lengths),n,n,n,n,n,exp["bypass_bytes"],ahead,wraps)):
            raise ValueError(f"{tag} phase {p['i']} LIST demand or session mismatch")
        pending,setup,publish,wait,close,settle = values[10:]
        # A queued successor at the last HEAD sample is not a timed overlap.
        if pending > ahead:
            raise ValueError(f"{tag} phase {p['i']} impossible PI backlog")
        if ((continuous and (setup or close or settle)) or
                (not n and any(values[10:])) or (n and (
                min(publish,wait)<=0 or (not continuous and not setup) or
                not 234375*len(lengths)<=settle<=close or
                setup+publish+close>p["rail"]["select"] or wait>p["rail"]["sd"]))):
            raise ValueError(f"{tag} phase {p['i']} LIST accounting mismatch")
        p["ring"] = dict(zip(FIELDS,values),session_lengths=lengths)
        if early_pi is not None:
            _check_pi(tag,p,rows[j+1],early_pi,1 if transition else landings,suffix_early=suffix_early)
    return result


def _check_pi(tag,p,row,active,landings=2,*,suffix_early=None):
    m = PI_ROW.fullmatch(row[5:]) if row.startswith(tag+",") else None
    if not m:
        raise ValueError(f"{tag} malformed RPI")
    values = tuple(map(int,m.groups()))
    n = p["ring"]["posted"]
    # Two-grant batches restart at the down cut. Single-grant PI stays serial.
    alternate = n//2 if landings == 2 else 0
    if isinstance(active, tuple):
        expert = p["resident_expert"]
        early = sum(count * (used & ~pin).bit_count()
                    for count, used, pin in zip(active, expert["used"], expert["pin"], strict=True))
    else:
        expert = p["resident_expert"]
        misses = sum((used & ~pin).bit_count()
                     for used, pin in zip(expert["used"], expert["pin"], strict=True))
        early = 26*misses if active else 0
    expert = p["resident_expert"]
    if "prefix" in expert:
        if suffix_early is None or any(not 0 <= k <= 11 for k in suffix_early):
            raise ValueError(f"{tag} prefix requires the selected suffix PI schedule")
        early += sum(count * (used & prefix).bit_count() for count, used, prefix in
                     zip(suffix_early, expert["used"], expert["prefix"], strict=True))
    if values[:4] != (p["i"],n-alternate,alternate,early):
        raise ValueError(f"{tag} phase {p['i']} PI schedule mismatch")
    use,release,join,span,wait,ready = values[4:]
    # Only non-prefetched transfers can reach join without a preceding sample.
    if not release <= use <= early or join > release + n-early:
        raise ValueError(f"{tag} phase {p['i']} impossible PI busy samples")
    # span includes compute. wait and ready are subsets of existing rails.
    if (not wait <= span <= p["ticks"] or wait > p["rail"]["pi"] or
            ready > p["ring"]["wait"] or bool(ready) != bool(early) or
            bool(wait) != bool(n) or bool(span) != bool(n)):
        raise ValueError(f"{tag} phase {p['i']} PI clock mismatch")
    p["rpi"] = dict(zip(PI_FIELDS,values))

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
