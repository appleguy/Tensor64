# Claude Sonnet 5.6 (tensor64-training-infra). Build RUNDIR/arm from RUNDIR/next.json (called by launch.sh).
# next.json: {"env": {T64_...: value or null to drop}, "looks": [...], "updates": N (optional),
#             "parent_step": step of the main run to grow from, or null for a fresh model,
#             "schedule_tail": {...} (optional, child only)}
import hashlib, json, os, re, shutil, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; M = Path("/srv/wNVM/t64/mainrun-20261220")   # R: the frozen code copy
D = Path(sys.argv[1]).resolve(); L1 = R / "work/trainer_core/l1"
raw = (D / "next.json").read_bytes(); spec = json.loads(raw)
known = {"env", "looks", "updates", "parent_step", "schedule_tail", "checkpoint_every", "stop", "role", "comparison", "control_run_id", "test", "data", "finish"}   # finish: overlay directory for the last updates (n1data/overlay.py)
DATA = ("mcore-c512-v1", "mcore-c512-v2-chat", "mcore-c512-v2-chatfacts")   # pinned sets under compass/
def stop(m): sys.exit("next.json: " + m)
if set(spec) - known: stop(f"unknown keys {sorted(set(spec) - known)}")
if not {"env", "looks", "parent_step"} <= set(spec): stop("env, looks and parent_step are required (parent_step null = fresh model)")
if "schedule_tail" in spec and spec["parent_step"] is None: stop("schedule_tail needs a parent")
src = "".join(p.read_text() for d in (L1, R / "pkg-launch/training", R / "pkg-launch/n1stack", R / "conv") for p in d.rglob("*.py"))
unread = sorted(k for k in spec["env"] if not re.search(rf"\b{re.escape(k)}\b", src))
if unread: stop(f"names the trainer never reads: {unread}")
base = json.loads((M / "arm/resolved.json").read_text())
env = dict(base["env"])
for k, v in spec["env"].items():
    env.pop(k, None) if v is None else env.update({k: str(v)})
if env.get("T64_CONTEXT") != "512": stop(f"context must be 512, got {env.get('T64_CONTEXT')}")
# launch review 12-22: no silent table size, no switch that is logged but has no reader on this path
if "T64_ENGRAM_O3_BITS" not in env: stop("set T64_ENGRAM_O3_BITS explicitly (the main arm has none; the model would default to 20)")
idle = sorted(k for k in ("T64_MICRO_ROWS", "T64_WSD", "T64_FUSED_ATTN", "T64_ATTN_CFG") if env.get(k) != base["env"].get(k))
if idle: stop(f"these switches do nothing on this trainer path: {idle}")
looks, updates = spec["looks"], spec.get("updates", base["updates"])
last = spec.get("stop", updates)
if not (looks and all(type(x) is int and x > 0 for x in looks) and all(a < b for a, b in zip(looks, looks[1:]))):
    stop("looks must be strictly increasing positive integers")
if looks[-1] != last or last > updates: stop(f"last look {looks[-1]} is not the intended stop {last} (updates {updates}; say \"stop\": N for a shorter run)")
if spec["parent_step"] is not None and len(looks) < 2: stop("a child needs a look after its parent step")
if not 0 < spec.get("checkpoint_every", 2048) <= looks[-1]: stop("checkpoint_every is past the last look, so no rolling save would happen")
if "decay_start" in spec.get("schedule_tail", {}) and spec["schedule_tail"]["decay_start"] >= last:
    stop("schedule_tail decay starts at or after the stop")
rows = (1 << 22) + 3 * (1 << int(env["T64_ENGRAM_O3_BITS"])) + 4 * (1 << int(env.get("T64_ENGRAM_O4_BITS", 18)))
print("shape:", dict(rows=rows, width=env.get("T64_ENGRAM_WIDTH", "32"), topk=env.get("T64_TOPK"), site2=env.get("T64_ENGRAM_SITE2", ""),
                     pkm=env.get("T64_PKM", "0"), host=env.get("T64_ENGRAM_HOST", "0"), save_every=spec.get("checkpoint_every", 2048), stop=last))
print("env vs main arm:", {k: (base["env"].get(k), env.get(k)) for k in sorted(set(env) | set(base["env"])) if base["env"].get(k) != env.get(k)})
if env.get("T64_QK_NORM") == "1":
    if env.get("T64_FUSED_ATTN") != "0": stop("T64_QK_NORM=1 needs T64_FUSED_ATTN=0")
    if spec["parent_step"] is not None: stop("T64_QK_NORM=1 is for a fresh model only (parents have no gains)")
os.environ.update(env)
sys.path[:0] = [str(R / "pkg-launch"), str(R / "conv"), str(L1.parent)]
from training.identity import atomic_json, check_arm, run_id_of, sha256_file
n = json.loads(json.dumps(base)); n.pop("lineage", None)
name = spec.get("data", DATA[0])
if name not in DATA: stop(f"data must be one of {DATA}")
if name != DATA[0]:
    if spec["parent_step"] is not None: stop("a child keeps its parent's data")
    n["data"]["path"] = f"/srv/wNVM/t64/compass/{name}"; n["data_sha"] = sha256_file(Path(n["data"]["path"]) / "manifest.json")
n["env"] = env; n["looks"] = spec["looks"]; n["execution"]["checkpoint_every"] = spec.get("checkpoint_every", 2048)
if "updates" in spec: n["updates"] = spec["updates"]
if "finish" in spec:
    from training.lineage import load_overlay, validate_overlay
    s = json.loads((Path(spec["finish"]) / "splice.json").read_text())
    if s["base"] != n["data"]["path"] or s["base_manifest_sha"] != n["data_sha"]: stop("finish overlay was built for another data set")
    validate_overlay(*load_overlay(s), s["start_row"], n["updates"] * n["data"]["global_rows"])
    if s["start_row"] // n["data"]["global_rows"] not in spec["looks"]: stop(f"add a look at {s['start_row'] // n['data']['global_rows']}, where the overlay starts")
    n["data"]["splice"] = s
B = spec.get("parent_step")
if B is not None:
    import torch, convert
    from training.lineage import validate_lineage
    from n1stack.manifest import verify_sources
    torch.set_num_threads(4)
    assert spec["looks"][0] == B, "a child's looks start at its parent step"
    parent = check_arm(M / "arm")
    child = D / f"run/train{B}/checkpoints/step-{B:08d}.ckpt"; child.parent.mkdir(parents=True, exist_ok=True)
    c = torch.load(M / f"run/train{B}/checkpoints/step-{B:08d}.ckpt", map_location="cpu", mmap=True, weights_only=False)
    c = convert.convert(c, str(L1), int(env.get("T64_ENGRAM_O3_BITS", 20)), int(env.get("T64_ENGRAM_WIDTH", 32)),
                        env.get("T64_ENGRAM_SITE2", ""), bool(int(env.get("T64_PKM", 0))), True, int(env["T64_ENGRAM_O4_BITS"]))
    c["n1"]["identity"]["sources"] = verify_sources(L1, trainer_commit=base["model"]["commit"])
    torch.save(c, child); del c
    with open(child, "rb") as f: os.fsync(f.fileno())
    shutil.copyfile(M / f"run/train{B}/steps.jsonl", child.parent.parent / "steps.jsonl")
    line = dict(parent_run_id=parent["run_id"], parent_resolved_sha=parent["resolved_sha"], parent_step=B,
                parent_trainer_commit=base["model"]["commit"], parent_checkpoint_sha256=sha256_file(child))
    if "schedule_tail" in spec: line["schedule_tail"] = spec["schedule_tail"]
    n["lineage"] = validate_lineage(line)
n["run_id"] = run_id_of(n)
A = D / "arm.new"
if A.exists(): os.rename(A, D / f"arm.stale.{os.getpid()}")   # left by a crash; launch.sh holds the run lock
A.mkdir()
shutil.copyfile(M / "arm/model.keras.json", A / "model.keras.json"); atomic_json(A / "resolved.json", n); check_arm(A)
(D / "next.sha256").write_text(hashlib.sha256(raw).hexdigest() + "  next.json\n")
os.rename(A, D / "arm")
print("built arm", n["run_id"][:12], "parent", B, "looks", n["looks"], "save every", n["execution"]["checkpoint_every"])
