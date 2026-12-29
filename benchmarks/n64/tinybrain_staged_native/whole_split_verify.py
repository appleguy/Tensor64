"""Compare compound and split effects from the emitted Flux guest."""
from pathlib import Path
import sys

control, split = map(Path,sys.argv[1:])
for name in ("ring-host.log","fault.log","strict-denial.log"):
    assert (control/name).read_bytes() == (split/name).read_bytes(), name

def dense(path):
    rows = (path/"dense.log").read_text().splitlines()
    return [r for r in rows if r.startswith("SPLIT_SD,")], [
        r for r in rows if r.startswith(("PI,","COLD_DONE,","DENSE,","DENSE_USE,"))]

before, original = dense(control)
after, changed = dense(split)
def receipt(rows):
    return [tuple(r.split(",")[1:]) for r in rows if r.startswith("PI,")]
assert receipt(original)==receipt(changed)
assert [r for r in original if not r.startswith("PI,")] == [
    r for r in changed if not r.startswith("PI,")]
assert not before and len(after)==692
posted = [r.split(",")[1:] for r in after]
assert sum(int(early) for lba,src,n,early in posted)==581
assert [(lba,src,int(n)*512) for lba,src,n,early in posted]==[
    (lba,src,int(n)) for lba,src,n in receipt(changed)[:len(posted)]]
assert "SPLIT_FAULT,fold,276,1,1" in (split/"cold-fault.log").read_text()
assert "SPLIT_FAULT,secondpi,113,1,0" in (split/"cold-fault.log").read_text()
assert "SPLIT_FAULT,pi,113,1,0" in (split/"cold-fault.log").read_text()
print(f"Matched dense effects {len(changed)}, split SD {len(posted)}, early 581, "
      f"bytes {sum(int(n)*512 for _,_,n,_ in posted)}, and unchanged routed/fault receipts.")
