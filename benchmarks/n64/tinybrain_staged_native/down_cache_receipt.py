"""TBDE early gate and down, direct cache policy is the only selector."""
try:
    from tinybrain_down_pages_log import validate as down
    from tinybrain_joint_cache_log import bind_cache
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    down = run_path(str(Path(__file__).with_name("down_pages_receipt.py")))["validate"]
    bind_cache = run_path(str(Path(__file__).with_name("joint_cache_receipt.py")))["bind_cache"]


def validate(lines, *, physical=True, indexed):
    tag = "TBDX" if indexed else "TBDK"
    return validate_cache(lines, physical=physical, indexed=indexed, tag=tag)


def validate_cache(lines, *, physical, indexed, tag):
    build = tag.lower()+"29"
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5]==","]
    def first(kind):
        return next((i for i,r in enumerate(rows) if r.startswith(tag+","+kind+",")), -1)
    start, end = first("DCACHE"), first("PAGES")
    if (not 0 < start < end or any(not r.startswith(tag+",") for r in rows)
            or not rows[0].startswith(tag+",MEDIA,build="+build+",")
            or not rows[start-1].startswith(tag+",ATPI,")):
        raise ValueError(f"{tag} needs DCACHE between ATPI and PAGES")
    base = ["TBDE,"+r[5:] for r in rows[:start]+rows[end:]]
    base[0] = base[0].replace(build,"tbde29",1)
    result = down(base,physical=physical,active=True)
    bind_cache(result,rows[start:end],tag,indexed)
    result["media"]["build"] = build
    result["terminal"] = rows[-1]
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
