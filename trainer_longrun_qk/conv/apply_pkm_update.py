# Claude Sonnet 5.6 (tensor64-training-infra). Apply engram's 12:29 lookup update (late add point) to the merged tree and re-pin the manifest.
import hashlib
from pathlib import Path
M = Path("/srv/wNVM/t64/nextmodel-20261222"); L = M / "work/trainer_core/l1"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def sub(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)
before = {n: sha(L / n) for n in ("model.py", "recipe_flags.py")}
import subprocess
R = Path("/srv/wNVM/t64/pkm-20261222")
for f in ("work/trainer_core/l1/pkm.py", "work/trainer_core/l1/recipe_flags.py", "pkg/n1stack/blocks.py"):
    d = subprocess.run(["diff", "-u", str(R / "v1" / f), str(R / f)], capture_output=True).stdout
    subprocess.run(["patch", "--no-backup-if-mismatch", str(M / f)], input=d, check=True)
p = L / "model.py"; s = p.read_text()
s = sub(s, """                if RF.PKM and visit == 1 and letter == 0:  # learned lookup, after pass 1
                    x = self.pkm(x, live)
""", """                asks = RF.PKM and visit == 1 and letter == 0  # learned lookup: the query is the state after pass 1
                if asks:
                    asked = x
                    if not RF.PKM_LATE:
                        x = self.pkm(x, live)
""")
s = sub(s, """                loads[site] = counts
""", """                loads[site] = counts
                if asks and RF.PKM_LATE:  # values one core later: the same sum as adding them before the next core
                    x = self.pkm(asked, live, onto=x)
""")
p.write_text(s); compile(s, str(p), "exec")
man = M / "pkg/n1stack/manifest.py"; t = man.read_text()
for n, old in before.items():
    assert old in t, n; t = t.replace(old, sha(L / n))
man.write_text(t)
print("merged tree updated")
