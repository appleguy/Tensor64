"""Apply the standard home selection to the TBJC scout with inlined jg_run."""
from pathlib import Path
import sys
import homes_v8 as h
from codesign.tick_e2e.joint_homes import select

text=sys.stdin.read()
out=Path(sys.argv[2])
# Only in this standalone invocation. The final link has no separate
# jg_run body, so omit that pair and include the actual lifecycle code.
h.CODE=tuple(k for k in h.CODE if k!="jg_run.constprop.0")+("jc_transition","jc_ack")
syms=h.linked(text)
h.OLD=syms["__boot_consoletype"][0]
def linked_select(*args,pairs,**kw):
    return select(*args,pairs=tuple(p for p in pairs if p[1] in syms and p[2] in syms),**kw)
h.select=linked_select
doc,witness=h.compile_plan(Path(sys.argv[1]),syms)
doc["bank"]=[syms[k][0] for k in ("jh_timeout_bank","jh_timeout_end")]
assert doc["homes"][0]["address"]==doc["bank"][0]
print(doc["bank"],doc["homes"],witness["landings"])
h.save(out,"carry_homes",doc)
h.save(out,"carry_homes_witness",witness)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
