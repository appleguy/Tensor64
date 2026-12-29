"""Early gate/up in both arms, with detached after- or before-PI down posts."""
import re

try:
    from tinybrain_joint_pages_log import validate as pages
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    pages = run_path(str(Path(__file__).with_name("joint_pages_receipt.py")))["validate"]

FIELDS = ("i","a","b","before","after","q4","q6")
ROW = re.compile("DPAGE" + "".join(f",{k}=([0-9]+)" for k in FIELDS))


def validate(lines, *, physical=True, active):
    tag,build = ("TBDE","tbde29") if active else ("TBDP","tbdp29")
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5]==","]
    first = next((i for i,r in enumerate(rows) if r.startswith(tag+",DPAGE,")), -1)
    end = len(rows)-3
    if (not 0 < first < end or any(not r.startswith(tag+",") for r in rows)
            or not rows[0].startswith(tag+",MEDIA,build="+build+",")
            or not rows[first-1].startswith(tag+",PAGES,") or not rows[end].startswith(tag+",IDS,")):
        raise ValueError(f"{tag} needs DPAGE after PAGES")
    base = ["TBY2,"+r[5:] for r in rows[:first]+rows[end:]]
    base[0] = base[0].replace(build,"tby229",1)
    result = pages(base,physical=physical,active=True,timed=True)
    phases = result["phases"][1:]
    if len(phases)!=end-first:
        raise ValueError(f"{tag} wrong down phase count")
    for p,row in zip(phases, rows[first:end]):
        exp = p["resident_expert"]
        missed = [(u & ~s).bit_count() for u,s in zip(exp["used"],exp["pin"],strict=True)]
        batches = sum(missed)
        half = sum(missed[l] for l in (0,3,6,9,10,11))
        q4 = batches-half
        before = 11*batches if active else 0
        wanted = (p["i"],6*batches,6*batches,before,11*batches-before,q4,half)
        m = ROW.fullmatch(row[5:])
        if (not m or tuple(map(int,m.groups()))!=wanted or exp["bypass"]!=28*batches
                or exp["bypass_bytes"]!=q4*686080+half*784384):
            raise ValueError(f"{tag} down shape or post order mismatch")
        p["dpage"] = dict(zip(FIELDS,wanted))
    result["media"]["build"] = build
    result["terminal"] = rows[-1]
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
