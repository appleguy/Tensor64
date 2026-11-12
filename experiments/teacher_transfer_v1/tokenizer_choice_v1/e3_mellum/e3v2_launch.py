#!/usr/bin/env python3
"""Launch E3 v2 train/eval jobs on Windows or Linux from one config (e3v2_paths.json).

usage: e3v2_launch.py train|eval ARM [--config F] [--save DIR] [--steps N] [--no-resume] [--dry]
Paths in the config are Windows-style; on Linux the drive letters are mapped. --save overrides
the save dir (used for dry runs written outside E:)."""
import argparse, hashlib, json, os, shutil, subprocess, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"]); ap.add_argument("arm")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "e3v2_paths.json"))
    ap.add_argument("--save"); ap.add_argument("--steps"); ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--skip-hash", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()
    c = json.load(open(a.config)); win = os.name == "nt"; arm = c["arms"][a.arm]
    dm = c["linux_drive_map"]
    def P(p):
        if win or p is None or len(p) < 2 or p[1] != ":": return p
        return dm[p[:2].upper()] + p[2:].replace("\\", "/")
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
        return h.hexdigest()
    def check(p, want):
        if a.skip_hash: return
        if sha(P(p)) != want: sys.exit(f"hash mismatch: {p}")
    code, old, repo = P(c["code"]), P(c["oldcode"]), P(c["repo"])
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(arm["gpu"]), PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([code, old, repo] if a.mode == "train" else [old, repo])
    py = c["python"]["windows" if win else "linux"]
    save = a.save or P(arm["save"])
    free_dir = save if os.path.isdir(save) else os.path.dirname(save)
    if not a.save and shutil.disk_usage(free_dir).free < c["min_free_gib"] * 2**30: sys.exit("E: reserve unavailable")
    if a.mode == "train":
        for rel, w in c["code_checks"].items(): check(os.path.join(code, rel.replace("\\", os.sep)), w)
        check_spec(P, c, sha, a)
        # The resume contract pins every option string except --save-dir, so Linux passes the exact
        # Windows-style strings and link_dir() makes them resolvable (symlink names == those strings).
        wsave = arm["save"] if not a.save else a.save
        wprofile = wsave + "\\profile" if not a.save else os.path.join(save, "profile")
        cmd = [py, os.path.join(code, "experiments", "t64_quality", "train_t64cs.py"), "--data-dir", c["data_dir"], "--save-dir", wsave,
               "--tokenizer", arm["tokenizer"], "--arch-file", arm["arch"], "--e3v2-spec", c["spec"], "--e3v2-spec-sha", c["spec_sha"],
               "--e3v2-arm", a.arm] + ([] if a.no_resume else ["--e3v2-resume"]) + ["--e3v2-checkpoint-every", "250", "--e3v2-prefetch", "--e3v2-global-target-ce"]
        args = list(c["train_args"])
        if a.steps: args[args.index("--steps") + 1] = a.steps
        cmd += args + ["--torch-profile-dir", wprofile] + a.extra
        if not win and not a.dry: os.makedirs(os.path.join(save, "profile"), exist_ok=True)
        cwd = repo if win else link_dir(P, c, [c["data_dir"], arm["save"], arm["save"] + "\\profile", arm["tokenizer"], arm["arch"], c["spec"]])
    else:
        e = c["eval"]
        check(e["scorer"], e["scorer_sha"]); check(e["answer_scorer"], e["answer_scorer_sha"])
        ck = os.path.join(save, "final.pt"); tok = os.path.join(P(arm["tokenizer"]), "tokenizer.json")
        cmds = [[py, P(e["scorer"]), "--panel", P(e["panel"]), "--panel-sha256", e["panel_sha"], "--checkpoint", ck, "--tokenizer", tok, "--out", os.path.join(save, "val-nll-per-byte.json")],
                [py, P(e["answer_scorer"]), "score", "--panel", P(e["answer_panel"]), "--panel-sha256", e["answer_panel_sha"], "--checkpoint", ck, "--tokenizer", tok,
                 "--out", os.path.join(save, "answer-bpb.json"), "--profile", os.path.join(save, "answer-bpb-profile.json")]]
        cwd = repo
    runs = [cmd] if a.mode == "train" else cmds
    for r in runs:
        print("RUN", " ".join(r), flush=True)
        if a.dry and a.mode == "eval": continue
        rc = subprocess.call(r, cwd=cwd, env=env)
        if rc: sys.exit(rc)

def link_dir(P, c, extra):
    """Linux: spec.json embeds Windows paths that the SHA-bound code opens verbatim (relative names on
    Linux). Make a cwd holding symlinks named with those exact strings, pointing at the mapped files."""
    d = c.get("linux_cwd", "/home/tech/t64-cwd"); os.makedirs(d, exist_ok=True)
    def walk(o):
        if isinstance(o, dict):
            for v in o.values(): yield from walk(v)
        elif isinstance(o, list):
            for v in o: yield from walk(v)
        elif isinstance(o, str) and len(o) > 3 and o[1:3] == ":\\": yield o
    for w in set(walk(json.load(open(P(c["spec"]))))) | set(extra):
        l = os.path.join(d, w)
        tgt = P(w)
        if w.startswith("C:") and not os.path.exists(tgt): tgt = P("E:" + w[2:])  # panel was moved C: -> E:
        if os.path.islink(l) and os.readlink(l) == tgt: continue  # both arms share this dir: no remove/create race
        tmp = f"{l}.{os.getpid()}"
        os.symlink(tgt, tmp); os.replace(tmp, l)
    return d

def check_spec(P, c, sha, a):
    if a.skip_hash: return
    if sha(P(c["spec"])) != c["spec_sha"]: sys.exit("spec hash mismatch")

if __name__ == "__main__": main()
