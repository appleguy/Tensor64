"""Run old (b2a6af9~1) or new trainer main() in-process; optional snapshot of latest.pt at a given step."""
import importlib.util, shutil, sys, os
from pathlib import Path
REPO = "/Volumes/NVM/AI Coding Projects/Tensor64"
sys.path.insert(0, REPO)
which, snap_step, *argv = sys.argv[1:]
if which == "old":
    spec = importlib.util.spec_from_file_location("train_old", os.path.join(os.path.dirname(__file__), "old/x/train_old.py"))
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
else:
    import experiments.t64_quality.train_t64cs as t
snap_step = int(snap_step)
orig = t.atomic_save
def save(obj, path):
    orig(obj, path)
    if snap_step and Path(path).name == "latest.pt" and obj["step"] == snap_step:
        shutil.copy(path, Path(path).with_name(f"latest_step{snap_step}.pt"))
t.atomic_save = save
sys.argv = ["train_t64cs.py", *argv]
t.main()
