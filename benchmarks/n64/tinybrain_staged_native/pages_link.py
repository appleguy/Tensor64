"""Check final NM streams against both generated witnesses and the live controller."""
import json,sys
from pathlib import Path
import joint_pages_v8 as pages, joint_attention_v8 as att, attention_check, joint_placement_v8 as v8
doc=pages.load(Path(sys.argv[1]),v8.load(Path(v8.__file__).parent/"placement.json"))
pair=sys.stdin.read().split("###\n")
assert len(pair)==2
for nm in pair:
    pages.verify_link(nm,doc)
    spans=att.verify_link(nm,Path(sys.argv[2]))
    _,exclude=attention_check.link(nm)
    for line in nm.splitlines():
        f=line.split()
        if len(f)==4 and f[-1] in ("v8c_pages","jvp_counts","jvp_early","jv_counts"):
            a,b=map(lambda s:int(s,16),f[:2])
            exclude[f[-1]]=[a,a+b]
    assert "v8c_pages" in exclude
    attention_check.validate_ranges(spans,list(exclude.values()),65536)
    print(spans,exclude["v8c_pages"])
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
