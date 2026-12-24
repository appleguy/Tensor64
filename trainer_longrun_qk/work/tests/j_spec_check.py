"""Static validation of the generated screen job specs (no jobs launched)."""
import importlib.util
import json
import re
import sys
from pathlib import Path

specs_dir = Path(sys.argv[1])
config_path = Path(sys.argv[2])
sys.path.insert(0, sys.argv[3])

from trainer_core.l1.schedule import normalize as normalize_schedule  # noqa: E402
from trainer_core.l1.train_dual import execution  # noqa: E402

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
loader = importlib.util.spec_from_file_location("t64config", config_path)
cfgmod = importlib.util.module_from_spec(loader)
loader.loader.exec_module(cfgmod)

ok = True
for path in sorted(specs_dir.glob("*.json")):
    s = json.loads(path.read_text())
    errs = []
    if not NAME_RE.match(s["name"]):
        errs.append("bad name")
    if not Path(s["tree"]).is_dir() or not Path(s["config_tree"]).is_dir():
        errs.append("missing tree")
    try:
        cfg = cfgmod.ArmConfig.from_env(
            {k: v for k, v in s["env"].items() if k.startswith("T64_")}, strict=True)
        digest = cfg.digest()
    except Exception as exc:  # noqa: BLE001
        errs.append(f"arm: {exc}")
        digest = None
    try:
        norm = normalize_schedule(s["schedule"])
        if norm["kind"] != s["schedule"]["kind"] or norm["end_step"] != s["steps"]:
            errs.append("schedule mismatch")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"schedule: {exc}")
    try:
        ex = execution("torch", "pinned", 25, s["checkpoint_every"],
                       s.get("qat", "none"), s.get("qat_start", 0))
    except Exception as exc:  # noqa: BLE001
        errs.append(f"qat: {exc}")
        ex = None
    if errs:
        ok = False
    print(json.dumps({"spec": path.name, "name": s["name"], "ok": not errs,
                      "errors": errs, "arm_digest": digest,
                      "schedule_kind": s["schedule"]["kind"],
                      "qat": ex["qat"] if ex else None,
                      "qat_start": ex["qat_start"] if ex else None,
                      "env_added_vs_base": None}))
print(json.dumps({"all_ok": ok, "spec_count": len(list(specs_dir.glob('n1scr-*.json')))}))
sys.exit(0 if ok else 1)
