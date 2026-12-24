"""Execution and evidence for a single Snakemake node, on the Slurm controller.

Dependency ordering and rebuilds belong to Snakemake. Only the machine wrappers
can submit or reattach to scheduler jobs. Data and weights stay out of MLflow.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib

from experiments.compass import LONG_LOOKS
from experiments.tracking import Tracker
from n1data.megatron import PACKING as NATIVE_PACKING
from training.identity import atomic_json, atomic_write, check_arm, sha256_bytes, sha256_file

WIDTHS = (128, 256, 512)
FAILED_STATES = frozenset(("FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY",
                           "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"))
TRAIN = {"continuous": ("continuous", 8), "split4": ("split", 4),
         "split8": ("split", 8), "long": ("long", 222), "full": ("full", 4096)}

COMPASS_STEPS = (4096, 8192, 16384)


def milestones(steps):
    if steps not in (COMPASS_STEPS, LONG_LOOKS):
        raise ValueError("unrecognized training schedule")
    train = {f"train{step}": (f"train{step}", step) for step in steps}
    resume = {f"train{step}": f"train{prior}" for prior, step in zip(steps, steps[1:])}
    looks = {f"look{step}": f"train{step}" for step in steps}
    return train, resume, looks


def arm_steps(arm):
    return LONG_LOOKS if arm["resolved"].get("data", {}).get("packing") == NATIVE_PACKING else COMPASS_STEPS


COMPASS_TRAIN, COMPASS_RESUME, COMPASS_LOOKS = milestones(COMPASS_STEPS)
CONTROL_RESUME = {"split8": "split4", "full": "long"}
CONTROL_LOOKS = {"screen": "long", "final": "full"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def call(command, **kwargs):
    print("+", *map(str, command), file=sys.stderr, flush=True)
    result = subprocess.run(list(map(str, command)), check=True, text=True,
                            stdout=subprocess.PIPE, **kwargs)
    return json.loads(result.stdout.strip().rpartition("\n")[-1])


def terminal_failure(exc):
    """A nonzero wrapper status alone does not settle a scheduler submission."""
    if not isinstance(exc, subprocess.CalledProcessError) or exc.returncode != 1:
        return None
    if not isinstance(exc.stdout, str):
        return None
    try:
        record = json.loads(exc.stdout.strip().rpartition("\n")[-1])
    except ValueError:
        return None
    if (isinstance(record, dict) and record.get("status") == "failed"
            and job_id(record.get("slurm_id"))
            and isinstance(record.get("slurm_state"), str)
            and record["slurm_state"].removesuffix("+") in FAILED_STATES):
        return {key: record[key] for key in ("slurm_id", "slurm_state")}
    return None


def job_id(value):
    return type(value) is int and value > 0


def identity_of(arm):
    return {k: arm[k] for k in ("run_id", "arm", "graph_sha", "binding_sha", "resolved_sha")}


def order_after(compass=False, *, steps=COMPASS_STEPS):
    """Scheduling constraints only. Do not give a scorer another panel's data."""
    before = {} if compass else {"continuous": "split8"}
    for phase in (milestones(steps)[2] if compass else CONTROL_LOOKS):
        for previous, current in zip(WIDTHS, WIDTHS[1:]):
            before[f"{phase}-doc{current}"] = f"{phase}-doc{previous}"
    return before


def graph(compass=False, *, continuation=False, steps=COMPASS_STEPS):
    require(not continuation or compass, "only Compass can import a scored control")
    require(steps == COMPASS_STEPS or (compass and not continuation),
            "fresh training cannot use a control predecessor")
    if compass:
        edges = {}
        _, resume, looks = milestones(steps)
        for index, (look, train) in enumerate(looks.items()):
            if continuation and index == 0:
                edges[train] = []  # read-only predecessor, never a job
                continue
            edges[train] = [] if index == 0 else [f"look{steps[index - 1]}", resume[train]]
            if continuation and index == 1:
                edges[train] = [resume[train]]
            edges.update({f"{look}-doc{width}": [train] for width in WIDTHS})
            edges[look] = [f"{look}-doc{width}" for width in WIDTHS]
        return edges
    return {
        "continuous": [], "split4": [], "split8": ["split4"],
        "restart": ["continuous", "split8"],
        "long": ["restart"], "parity": ["long", "restart"],
        **{f"screen-doc{n}": ["parity", "long"] for n in WIDTHS},
        "screen": [f"screen-doc{n}" for n in WIDTHS],
        "full": ["screen", "long"],
        **{f"final-doc{n}": ["full"] for n in WIDTHS},
        "report": [f"final-doc{n}" for n in WIDTHS] + ["parity", "full"],
    }


def check_receipt(r, arm, step, folder):
    updates = arm["resolved"]["updates"]
    expect = {**identity_of(arm), **arm["revision"], "step": step,
              "updates": updates, "status": "complete" if step == updates else "partial"}
    require(all(r.get(k) == v for k, v in expect.items()), "wrong training receipt")
    require(r["progress"][:2] == [arm["resolved"]["data"]["global_rows"] * step, step]
            and 0 < r["progress"][3] <= r["progress"][2], "wrong progress")
    checkpoint = folder / "checkpoints" / f"step-{step:08d}.ckpt"
    export = folder / "export/model.pt"
    require(Path(r["export"]).resolve() == export and Path(r["lightning_ckpt"]).resolve() == checkpoint,
            "checkpoint or export path changed")
    require(checkpoint.stat().st_size == r["checkpoint_bytes"] and
            sha256_file(export) == r["export_sha256"], "checkpoint size or export digest changed")
    return checkpoint


def read_marker(folder, stage, identity):
    marker = folder / "done" / (stage + ".json")
    raw = marker.read_bytes()
    receipt = json.loads(raw)
    require(receipt["status"] == "success" and receipt["stage"] == stage and
            type(receipt["attempt"]) is int and receipt["attempt"] >= 1 and
            all(receipt.get(k) == v for k, v in identity.items()), f"wrong upstream receipt: {stage}")
    evidence = folder / "attempts" / stage / str(receipt["attempt"]) / "success.json"
    require(evidence.read_bytes() == raw, f"modified receipt: {stage}")
    return receipt, sha256_bytes(raw)


def trace_prefix(folder, step, digest):
    with (folder / "steps.jsonl").open("rb") as stream:
        prefix = b"".join(stream.readline() for _ in range(step))
    require(sha256_bytes(prefix) == digest, "resume trace prefix mismatch")


def verify_recovery(folder, receipt, step, previous):
    """Check both the issued parent and the actual in-stage restart."""
    if "recovery" not in receipt:
        return
    r = receipt["recovery"]
    observed = r["resumed"]
    cursor, resumed, live, supervised = observed["progress"]
    require(step in LONG_LOOKS and r["stage"] ==
            dict(schema=1,run=receipt["run_id"],start=previous["step"],stop=step,
                 parent=previous["checkpoint_sha256"]), "wrong recovery stage")
    require(previous["step"] < resumed < step and resumed % 8192 == 0 and cursor == 64*resumed
            and 0 < supervised <= live
            and re.fullmatch("[0-9a-f]{64}", observed["checkpoint_sha256"]) is not None,
            "wrong recovery progress")
    trace_prefix(folder,resumed,r["trace_sha256"])
    with (folder/"steps.jsonl").open("rb") as stream:
        for _ in range(resumed):
            stream.readline()
        first = json.loads(stream.readline())
    require(first["step"] == resumed+1 and
            first["batch_sha256"] == observed["next_batch_sha256"],
            "restart used the wrong next batch")


def owner_summary(result):
    return {"schema": 1, "qualification": {"status": "exact", "updates": 8, "long_status": "exact"},
            "scores": result["panels"]}


def verify_product(folder, record, *, compass=False):
    """Check the files behind a recovered success, including an interrupted publish."""
    name = record["stage"]
    result = record["result"]
    directory = folder / "attempts" / name / str(record["attempt"])
    train = {**COMPASS_TRAIN, **milestones(LONG_LOOKS)[0]} if compass else TRAIN
    if name in train:
        base, step = train[name]
        path = folder / base
        require(sha256_file(directory / "training.json") == result["training_sha256"],
                "saved training receipt has changed")
        if sha256_file(path / "checkpoints" / f"step-{step:08d}.ckpt") != result["checkpoint_sha256"]:
            raise ValueError("saved checkpoint has changed")
        # Split8 appends to the trace and replaces the weights-only export.
        if name == "split4" and (folder / "attempts/split8").exists():
            trace_prefix(path, step, result["trace_sha256"])
            return
        require(sha256_file(path / "steps.jsonl") == result["trace_sha256"] and
                sha256_file(path / "export/model.pt") == result["export_sha256"],
                "saved training evidence has changed")
    elif "-doc" in name:
        phase, panel = name.split("-")
        require(sha256_file(folder / phase / (panel + ".npz")) == result["score_sha256"],
                "saved score has changed")
    elif name in ("restart", "parity"):
        require(sha256_file(directory / "qualification.json") == result["qualification_sha256"],
                "saved qualification has changed")
    else:
        require(sha256_file(directory / "comparison.json") == result["comparison_sha256"],
                "saved comparison has changed")


def recipe_fingerprint(artifacts):
    """All package inputs except the three coordinator files changed for the handoff."""
    adapters = {"Makefile", "workflow/compass.smk", "experiments/production.py"}
    require(adapters <= set(artifacts) and "training/fit.py" in artifacts, "missing release inputs")
    same = {k: v for k, v in artifacts.items() if k not in adapters}
    return sha256_bytes(json.dumps(same, sort_keys=True).encode())


def ce_reference(run, root, arm, digest):
    """Check an explicitly pinned historical control without editing its receipts."""
    from n1stack.release import no_links, read_file

    require(re.fullmatch(r"[a-f0-9]{64}", digest) is not None, "invalid control reference digest")
    file = run / "references" / (digest + ".json")
    no_links(file)
    return verify_ce_reference(run, root, arm, digest, read_file(file))


def verify_ce_reference(run, root, arm, digest, raw):
    """Also usable for read-only verification before staging the pinned reference."""
    from experiments.compare import compare
    from n1stack.release import no_links, strict_object, reject_constant

    require(sha256_bytes(raw) == digest, "control reference changed")
    require(arm["resolved"].get("variant") == "ce" and "distillation" not in arm["resolved"],
            "control reference requires CE")
    ref = json.loads(raw, object_pairs_hook=strict_object, parse_constant=reject_constant)
    require(ref["run_id"] == arm["run_id"] and
            recipe_fingerprint(read(root / "deploy.json")["artifacts"]) == ref["recipe_sha256"],
            "control run or recipe changed")
    marker, pin = read_marker(run, "train4096", identity_of(arm))
    job = ref["training_job"]
    require(job_id(job) and marker["slurm_id"] == job and pin == ref["marker_sha256"]
            and not marker["inputs"] and marker["source_commit"] == ref["source"]
            and marker["execution_sha256"] == ref["training_execution"]
            and marker["result"] == ref["training"] and marker["result"]["step"] == 4096,
            "control training provenance mismatch")
    attempt = run / "attempts/train4096" / str(marker["attempt"])
    require(not (attempt / "failure.json").exists(), "conflicting control outcome")
    verify_product(run, marker, compass=True)
    check_receipt(read(attempt / "training.json"), arm, 4096, run / "train4096")
    scores = run / f"reference{job}"
    files = []
    jobs = {job}
    for width in WIDTHS:
        panel = f"doc{width}"
        path = scores / (panel + ".npz")
        no_links(path)
        result_file = scores / f"stage{width}.json"
        scheduler = path.with_suffix(".npz.slurm.json")
        job_file = scheduler.with_suffix(".id")
        for item in (result_file, scheduler, job_file):
            no_links(item)
        result = read(result_file)
        recorded = ref["scores"][panel]
        require(result["status"] == result["code"] == "ok" and Path(result["out"]) == path
                and job_id(result["slurm_id"]) and result["slurm_id"] not in jobs
                and job_file.read_text().strip() == str(result["slurm_id"])
                and read(scheduler) == {"doc": width, "sha": marker["result"]["export_sha256"],
                                       "resolved_sha256": arm["resolved_sha"], "keras_sha256": arm["graph_sha"]}
                and result["slurm_id"] == recorded["slurm"]
                and result["out_sha256"] == recorded["sha256"] == sha256_file(path),
                f"control score changed: {panel}")
        jobs.add(result["slurm_id"])
        files.append(("ctrl", path))
    panels = validate_scores(compare("ctrl", files), arm, marker["result"], WIDTHS)
    require(panels == ref["panels"], "control panel summary changed")
    return {"sha256": digest, "marker_sha256": pin}


def check_revision(record, digest, release, reference):
    if reference and record["stage"] == "train4096":
        require(digest == reference["marker_sha256"], "control marker changed after verification")
        return
    require(all(record.get(k) == release[k] for k in ("source_commit", "execution_sha256"))
            and record.get("ce_reference") == (reference["sha256"] if reference else None),
            f"saved {record['stage']} belongs to another execution, preserve it before redeploying")


def audit(run, identity, release, target=None, *, compass=False, reference=None, steps=COMPASS_STEPS):
    """Check dependency edges even when Snakemake finds all outputs up to date."""
    edges = graph(compass=compass, continuation=reference is not None, steps=steps)
    train, resume, _ = milestones(steps)
    required = set()
    if reference:
        required.add("train4096")
        require(not any((run / "done").glob("look4096*.json")), "mixed first-look evidence")

    def visit(name):
        if name not in required:
            required.add(name)
            for parent in edges[name]:
                visit(parent)

    if target is not None:
        visit(target)
    digests, records = {}, {}
    for name, parents in edges.items():
        marker = run / "done" / (name + ".json")
        if not marker.exists():
            require(name not in required, f"missing required stage: {name}")
            continue
        record, digest = read_marker(run, name, identity)
        check_revision(record, digest, release, reference)
        require(all(k in digests for k in parents) and
                record["inputs"] == {k: digests[k] for k in parents},
                f"changed or missing dependency for {name}")
        attempt = run / "attempts" / name / str(record["attempt"])
        require(not (attempt / "failure.json").exists(), f"conflicting outcomes for {name}")
        # Existing markers can suppress scheduler work even without an explicit
        # target. Check the products they refer to before accepting a recovery.
        if name in required or compass:
            verify_product(run, record, compass=compass)
            if compass and name in resume:
                previous = records[resume[name]]["result"]
                receipt = read(attempt / "training.json")
                trace_prefix(run / train[name][0], previous["step"], previous["trace_sha256"])
                verify_recovery(run / train[name][0], receipt, train[name][1], previous)
                require(receipt["restart"]["checkpoint_sha256"] == previous["checkpoint_sha256"]
                        and receipt["restart"]["progress"] == previous["progress"],
                        f"saved {name} resumed the wrong checkpoint")
            if name == "report":
                require(read(run / "summary.json") == owner_summary(record["result"]),
                        "saved summary disagrees with final scores")
        digests[name] = digest
        records[name] = record
    return len(digests)


def validate_scores(result, arm, training, widths):
    require(result["progress"] == training["progress"] and
            set(result["panels"]) == {f"doc{w}" for w in widths}, "wrong scoring progress or panels")
    summaries = {}
    for key, row in result["panels"].items():
        item = row["arms"][arm["arm"]]
        if arm["resolved"].get("study") == "n1-compass":
            require(item.get("study") == "n1-compass" and
                    item.get("variant") == arm["resolved"]["variant"],
                    "score has wrong or missing Compass variant")
        require(item["run_id"] == arm["run_id"] and item["graph_sha256"] == arm["graph_sha"]
                and item["binding_sha256"] == arm["binding_sha"]
                and item["checkpoint_sha256"] == training["export_sha256"],
                "score does not belong to the requested export")
        summaries[key] = {"targets": row["targets"], "mean_nll": item["mean_nll"]}
    return summaries


def load_arm(home, root, arm_dir=None):
    if arm_dir is None:
        source = root / "inputs/ctrl"
        arm = check_arm(source)
        require(arm["arm"] == "ctrl" and arm["resolved"]["updates"] == 4096,
                "control qualification requires the full control recipe")
        return source, arm

    source = Path(arm_dir).resolve(strict=True)
    require(source.parent.parent == home.resolve() / "compass"
            and len(source.parent.name) == 64
            and all(char in "0123456789abcdef" for char in source.parent.name)
            and source.name in ("ce", "kd1"), "Compass arm is outside its pair directory")
    from experiments.compass import verify_pair

    verify_pair(source, root)
    arm = check_arm(source)
    require(arm["arm"] == "ctrl" and arm["resolved"].get("study") == "n1-compass"
            and arm["resolved"].get("variant") == source.name
            and arm["resolved"]["updates"] == arm_steps(arm)[-1],
            "Compass execution requires the full Compass control topology and matching variant")
    return source, arm


class Stage:
    def __init__(self, home, root, stage, out, deps, *, arm_dir=None, reference=None):
        self.home, self.root, self.stage = home, root, stage
        self.compass = arm_dir is not None
        self.source, self.arm = load_arm(home, root, arm_dir)
        steps = arm_steps(self.arm) if self.compass else COMPASS_STEPS
        self.train, self.resume, self.looks = milestones(steps) if self.compass else (TRAIN, CONTROL_RESUME, CONTROL_LOOKS)
        self.run = home / "runs" / self.arm["run_id"]
        self.out = self.run / "done" / (stage + ".json")
        self.identity = identity_of(self.arm)
        self.reference = reference
        edges = graph(compass=self.compass, continuation=reference is not None, steps=steps)
        if "screen" in self.arm["resolved"]:
            step = COMPASS_STEPS[0]
            allowed = {f"train{step}", f"look{step}", *(f"look{step}-doc{w}" for w in WIDTHS)}
            require(self.compass and reference is None and stage in allowed,
                    "ordinary screen is restricted to the first look")
        if reference:
            require(self.arm["resolved"]["variant"] == "ce" and stage != "train4096",
                    "control predecessor is read-only")
        require(stage in edges, "stage is not part of the selected plan")
        expected = [self.out.with_name(x + ".json") for x in edges[stage]]
        require(out == self.out and deps == expected, "wrong workflow node or prerequisites")
        snapshots = {p.stem: read_marker(self.run, p.stem, self.identity) for p in deps}
        self.deps = {key: item[0] for key, item in snapshots.items()}
        self.inputs = {key: item[1] for key, item in snapshots.items()}
        self.metrics = {}
        self.job = None
        self.invoked = False
        self.failed_jobs = []
        self.terminal = None

    def invoke(self, cmd):
        # The same command and predecessor must survive an ambiguous reply.
        if self.failed_jobs:
            cmd = [*cmd, "--retry-job", str(self.failed_jobs[-1])]
        start = read(self.attempt / "start.json")
        intent = {"start": start, "argv": list(map(str, cmd))}
        pending = self.attempt / "wrapper.json"
        if pending.exists():
            require(read(pending) == intent, "wrapper command differs from attempt")
        else:
            if self.compass and self.stage in self.train and self.failed_jobs:
                # A new Slurm attempt would reload the preceding milestone. Never
                # replay over a sealed or partially published destination. A lost
                # reply on an already issued command still goes through reattach.
                dest = self.run / self.train[self.stage][0]
                require(not any((dest / "checkpoints").glob("*.ckpt"))
                        and not os.path.lexists(dest / "receipt.json")
                        and not os.path.lexists(dest / "export/model.pt"),
                        "failed training left artifacts, reconcile before replacement")
            atomic_json(pending, intent)
        self.invoked = True
        try:
            response = call(cmd)
        except subprocess.CalledProcessError as exc:
            terminal = terminal_failure(exc)
            if terminal and terminal["slurm_id"] not in self.failed_jobs:
                self.observe_job(terminal)
                self.terminal = terminal
            raise
        require(isinstance(response, dict) and response.get("status") == "ok",
                "wrapper did not report success")
        self.observe_job({"slurm_id": response.get("slurm_id")})
        return response

    def observe_job(self, observation):
        job = observation["slurm_id"]
        require(job_id(job) and job not in self.failed_jobs, "invalid or previously failed Slurm job ID")
        saved = self.attempt / "scheduler.json"
        evidence = {**observation, "wrapper_sha256": sha256_file(self.attempt / "wrapper.json")}
        if saved.exists():
            require(read(saved) == evidence, "scheduler observation changed")
        else:
            atomic_json(saved, evidence)
        self.job = job

    def check_scheduler(self, folder, intent, observation):
        pending = folder / "wrapper.json"
        saved = folder / "scheduler.json"
        if observation is None:
            require(not pending.exists() and not saved.exists(), "local attempt has scheduler evidence")
            return
        require(pending.is_file() and saved.is_file(), "scheduler intent or observation missing")
        command = read(pending)
        argv = command.get("argv")
        expected_wrapper = self.home / ("bin/n1s-train" if self.stage in self.train else "bin/n1s-score")
        retry = intent["retry_job"]
        require(command.get("start") == intent
                and isinstance(argv, list) and len(argv) >= 2 and argv[0] == str(expected_wrapper)
                and all(isinstance(arg, str) for arg in argv)
                and (argv[-2:] == ["--retry-job", str(retry)] if retry else "--retry-job" not in argv)
                and read(saved) == {**observation, "wrapper_sha256": sha256_file(pending)},
                "scheduler evidence disagrees with attempt")


    def training(self):
        name, step = self.train[self.stage]
        folder = self.run / name
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [self.home / "bin/n1s-train", "--arm-dir", self.source, "--out", folder,
               "--stop-after", step]
        previous = self.resume.get(self.stage)
        if previous:
            origin, start = self.train[previous]
            source = self.run / origin
            checkpoint = source / "checkpoints" / f"step-{start:08d}.ckpt"
            reference = self.deps[previous]["result"]
            require(sha256_file(checkpoint) == reference["checkpoint_sha256"],
                    "resume checkpoint changed")
            if source != folder:
                # Seed a distinct destination and retain the earlier trace and export.
                if self.compass:
                    verify_product(self.run, self.deps[previous], compass=True)
                trace = source / "steps.jsonl"
                require(sha256_file(trace) == reference["trace_sha256"], "predecessor trace changed")
                if not (folder / "steps.jsonl").exists():
                    atomic_write(folder / "steps.jsonl", trace.read_bytes())
            trace_prefix(folder, start, reference["trace_sha256"])
            cmd += ["--resume", checkpoint]
        response = self.invoke(cmd)
        r = read(folder / "receipt.json")
        require(r == response["receipt"], "wrapper returned a different receipt")
        checkpoint = check_receipt(r, self.arm, step, folder)
        if previous:
            require(r["restart"]["checkpoint_sha256"] == reference["checkpoint_sha256"]
                    and r["restart"]["progress"] == reference["progress"],
                    "trainer resumed from a different point")
            trace_prefix(folder, start, reference["trace_sha256"])
            verify_recovery(folder, r, step, reference)
        atomic_json(self.attempt / "training.json", r)
        last = r["losses"][-1]
        require(len(r["losses"]) == last["step"] == step, "missing updates")
        self.metrics.update(loss=last["loss"], grad_norm=last["grad_norm"], updates=step,
                            valid_targets=r["progress"][3], seconds=r["seconds"])
        for k, v in (r.get("steady") or {}).items():
            if type(v) in (float, int):
                self.metrics["steady." + k] = v
        return {"step": step, "progress": r["progress"], "model_state_sha256": r["model_state_sha256"],
                "training_sha256": sha256_file(self.attempt / "training.json"),
                "trace_sha256": sha256_file(folder / "steps.jsonl"),
                "checkpoint_sha256": sha256_file(checkpoint), "export_sha256": r["export_sha256"]}

    def qualify(self):
        for name in ("continuous", "split8", "long"):
            if name in self.deps:
                verify_product(self.run, self.deps[name])
        proof = self.attempt / "qualification.json"
        cmd = [self.home / "venv-train/bin/python", "-m", "experiments.qualify",
               "--arm-dir", self.source, "--continuous", self.run / "continuous",
               "--resumed", self.run / "split", "--out", proof]
        if self.stage == "parity":
            cmd.extend(["--long", self.run / "long", "--baseline", self.root / "inputs/job79.jsonl",
                        "--production-reference", self.root / "inputs/job42.jsonl"])
        call(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "KERAS_BACKEND": "torch",
                       "PYTHONPATH": str(self.root)})
        r = read(proof)
        require(r["qualified"] is True and r["status"] == "exact" and
                r["run_id"] == self.arm["run_id"] and r["binding_sha"] == self.arm["binding_sha"]
                and (self.stage != "parity" or (r["long"]["status"] == "exact"
                     and r["long"]["baseline"]["job"] == 42
                     and r["long"]["baseline"]["projection_sha256"] == sha256_file(self.root / "inputs/job42.jsonl")
                     and r["long"]["benchmark"]["baseline"]["job"] == "79"
                     and r["long"]["benchmark"]["exact_trace"]["batches"]["matches"] == 222)),
                "control did not qualify")
        return {"status": "exact", "qualification_sha256": sha256_file(proof)}

    def score(self):
        from experiments.compare import compare

        phase, width = self.stage.split("-doc")
        name = self.looks[phase]
        ref = self.deps[name]["result"]
        output = self.run / phase / f"doc{width}.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        export = self.run / name / "export/model.pt"
        require(sha256_file(export) == ref["export_sha256"], "scoring export changed")
        response = self.invoke([self.home / "bin/n1s-score", "--arm-dir", self.source,
                                "--export", export, "--sha", ref["export_sha256"],
                                "--doc", width, "--out", output])
        require(sha256_file(output) == response["out_sha256"], "score changed after return")
        report = compare("ctrl", [("ctrl", output)], allow_partial=True)
        summaries = validate_scores(report, self.arm, ref, [int(width)])
        self.metrics.update(summaries["doc" + width])
        return {"score_sha256": response["out_sha256"], **summaries["doc" + width]}

    def aggregate(self):
        from experiments.compare import compare

        phase = "final" if self.stage == "report" else self.stage
        name = self.looks[phase]
        files = []
        for w in WIDTHS:
            panel = self.run / phase / f"doc{w}.npz"
            require(self.deps[f"{phase}-doc{w}"]["result"]["score_sha256"] == sha256_file(panel),
                    "score changed before comparison")
            files.append(("ctrl", panel))
        report = compare("ctrl", files)
        train_record, train_sha = read_marker(self.run, name, self.identity)
        require(all(self.deps[f"{phase}-doc{w}"]["inputs"][name] == train_sha for w in WIDTHS),
                "panel input receipts do not match the training receipt")
        ref = train_record["result"]
        summaries = validate_scores(report, self.arm, ref, WIDTHS)
        atomic_json(self.attempt / "comparison.json", report)
        for key, entry in summaries.items():
            self.metrics[key + ".nll"] = entry["mean_nll"]
        if self.stage == "report":
            require(self.deps["parity"]["result"]["status"] == "exact" and ref["step"] == 4096,
                    "control qualification incomplete")
        return {"panels": summaries, "progress": report["progress"],
                "comparison_sha256": sha256_file(self.attempt / "comparison.json")}

    def execute(self):
        if self.stage in self.train:
            return self.training()
        if self.stage in ("restart", "parity"):
            return self.qualify()
        return self.score() if "-doc" in self.stage else self.aggregate()

    def finish_failure(self, tracker, resolved, intent, observation):
        mid = intent["mlflow_id"]
        if observation and tracker.client.get_run(mid).info.status == "RUNNING":
            require(tracker.start(resolved, self.stage, intent["attempt"], slurm_job_id=observation["slurm_id"],
                                  execution_sha256=intent["execution_sha256"]) == mid,
                    "MLflow run changed while recording failure")
        tracker.fail(mid, expected=intent)

    def publish(self, tracker, release):
        """Recover a durable completed attempt without submitting again on a lost reply."""
        revision = {key: release[key] for key in ("source_commit", "execution_sha256")}
        if self.reference:
            revision["ce_reference"] = self.reference["sha256"]
        for name, prior in self.deps.items():
            check_revision(prior, self.inputs[name], release, self.reference)
            if name not in self.train:
                verify_product(self.run, prior, compass=self.compass)
        attempts = self.run / "attempts" / self.stage
        attempts.mkdir(exist_ok=True, parents=True)
        numbers = sorted(int(p.name) for p in attempts.iterdir() if p.name.isdecimal())
        require(numbers == list(range(1, len(numbers) + 1)), "attempt history has gaps")
        number = max(1, len(numbers))
        resolved = self.source / "resolved.json"
        binding = {**self.identity, **revision, "stage": self.stage, "inputs": self.inputs}
        for previous in numbers:
            folder = attempts / str(previous)
            failed = folder / "failure.json"
            if not failed.is_file():
                require(previous == number, "attempt history contains an unresolved predecessor")
                break
            record = read(failed)
            intent = read(folder / "start.json")
            retry = self.failed_jobs[-1] if self.failed_jobs else None
            require(record.get("status") == "failed" and not (folder / "success.json").exists()
                    and intent == {**binding, "attempt": previous, "mlflow_id": record["mlflow_id"],
                                   "retry_job": retry}
                    and all(record.get(key) == val for key, val in intent.items()),
                    "failure receipt disagrees with requested attempt")
            observation = None
            if "slurm_id" in record or "slurm_state" in record:
                job = record.get("slurm_id")
                state = record.get("slurm_state")
                require(job_id(job) and job not in self.failed_jobs and isinstance(state, str)
                        and state.removesuffix("+") in FAILED_STATES, "invalid scheduler failure receipt")
                observation = {"slurm_id": job, "slurm_state": state}
            self.check_scheduler(folder, intent, observation)
            self.finish_failure(tracker, resolved, intent, observation)
            if observation:
                self.failed_jobs.append(job)
            number = max(number, previous + 1)
        binding["retry_job"] = self.failed_jobs[-1] if self.failed_jobs else None
        self.attempt = attempts / str(number)
        self.attempt.mkdir(exist_ok=True)
        success = self.attempt / "success.json"
        recovering = success.exists()
        if not recovering:
            intent_file = self.attempt / "start.json"
            prior_intent = None
            if intent_file.exists():
                prior_intent = read(intent_file)
                require(prior_intent == {**binding, "attempt": number, "mlflow_id": prior_intent["mlflow_id"]},
                        "unfinished attempt changed, reconcile before retry")
            pending = self.attempt / "wrapper.json"
            require(pending.is_file() or not any((self.attempt / name).exists()
                    for name in ("scheduler.json", "unresolved.json")), "wrapper intent missing")
            if pending.exists():
                require(prior_intent is not None and read(pending).get("start") == prior_intent,
                        "wrapper intent differs from attempt")
                self.invoked = True
            mid = tracker.start(resolved, self.stage, number, execution_sha256=revision["execution_sha256"])
            intent = {**binding, "attempt": number, "mlflow_id": mid}
            if prior_intent is not None:
                require(prior_intent == intent, "tracking attempt changed, reconcile before retry")
            else:
                atomic_json(intent_file, intent)
            try:
                result = self.execute()
            except (ValueError, OSError, KeyError, TypeError, IndexError,
                    RuntimeError, subprocess.CalledProcessError) as exc:
                code = getattr(exc, "returncode", None)
                if self.invoked and self.terminal is None:
                    # Keep the same attempt open. Do not give another job an
                    # attempt number while any earlier submission is unresolved.
                    atomic_json(self.attempt / "unresolved.json", {**intent, "status": "unresolved",
                                "reason": type(exc).__name__, "exit_code": code,
                                "slurm_id": self.job, "time": time.time()})
                    raise
                atomic_json(self.attempt / "failure.json", {**intent, **(self.terminal or {}), "status": "failed",
                            "reason": type(exc).__name__, "exit_code": code, "time": time.time()})
                self.finish_failure(tracker, resolved, intent, self.terminal)
                raise
            atomic_json(success, {**intent, "status": "success", "result": result,
                                  "time": time.time(), "metrics": self.metrics, "slurm_id": self.job})
        record = read(success)
        require(record["status"] == "success" and record["attempt"] == number
                and read(self.attempt / "start.json") == {**binding, "attempt": number,
                                                          "mlflow_id": record["mlflow_id"]}
                and all(record.get(k) == v for k, v in binding.items()),
                "stored attempt disagrees with requested evidence")
        job = record["slurm_id"]
        scheduled = self.stage in self.train or "-doc" in self.stage
        require((job_id(job) and job not in self.failed_jobs) if scheduled else job is None,
                "stored success has the wrong scheduler identity")
        self.check_scheduler(self.attempt, read(self.attempt / "start.json"),
                             {"slurm_id": job} if scheduled else None)
        if recovering:
            verify_product(self.run, record, compass=self.compass)
        mid = record["mlflow_id"]
        if tracker.client.get_run(mid).info.status == "RUNNING":
            if record["slurm_id"]:
                require(tracker.start(resolved, self.stage, number, slurm_job_id=record["slurm_id"],
                                      execution_sha256=revision["execution_sha256"]) == mid,
                        "MLflow run changed while submitting")
            tracker.log(mid, metrics=record["metrics"], step=record["result"].get("step", 0),
                        artifacts={"receipt": str(success.relative_to(self.run))})
        tracker.finish(mid, success)
        if self.stage == "report":
            summary = owner_summary(record["result"])
            target = self.run / "summary.json"
            if target.exists():
                require(read(target) == summary, "saved summary disagrees with final scores")
            else:
                atomic_json(target, summary)
        atomic_write(self.out, success.read_bytes())
        print(json.dumps({"stage": self.stage, "attempt": number, "job": record["slurm_id"],
                          "metrics": record["metrics"], "status": record["status"]}), flush=True)


def main():
    from experiments.deployment import verify_install

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stage")
    action.add_argument("--check-existing", action="store_true")
    action.add_argument("--verify-target")
    parser.add_argument("--arm-dir", type=Path)
    parser.add_argument("--ce-reference", help="digest of an independently scored ordinary first leg")
    parser.add_argument("--out", type=Path)
    parser.add_argument("deps", nargs="*", type=Path)
    args = parser.parse_args()
    compass = args.arm_dir is not None
    home = args.home.resolve(strict=True)
    root = Path.cwd().resolve()
    require(root == (home / "pkg").resolve(strict=True), "run from the installed package")
    release = verify_install(root, home, compass=compass)
    profile = tomllib.loads((home / "config/machine.toml").read_text())
    _, arm = load_arm(home, root, args.arm_dir)
    steps = arm_steps(arm) if compass else COMPASS_STEPS
    edges = graph(compass=compass, continuation=args.ce_reference is not None, steps=steps)
    if any(value is not None and value not in edges for value in (args.stage, args.verify_target)):
        parser.error("stage or target is not part of the selected execution plan")
    run_id = arm["run_id"]
    require(compass or run_id == release["run_id"], "deployed control identity changed")
    run = home / "runs" / run_id
    run.mkdir(exist_ok=True, parents=True)
    # Only one coordinator may own an attempt, including manual reruns.
    with (run / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reference = None
        if args.ce_reference is not None:
            reference = ce_reference(run, root, arm, args.ce_reference)
        if args.stage is None:
            identity = identity_of(arm)
            count = audit(run, identity, release, args.verify_target, compass=compass, reference=reference,
                          steps=steps)
            print(json.dumps({"stages": count, "verified_target": args.verify_target,
                              "execution_sha256": release["execution_sha256"]}))
            return
        if args.out is None:
            parser.error("--stage requires --out")
        if reference:
            require(not any((run / "done").glob("look4096*.json")), "mixed first-look evidence")
        job = Stage(home, root, args.stage, args.out, args.deps, arm_dir=args.arm_dir, reference=reference)
        require(job.run == run, "deployment changed while acquiring the coordinator lock")
        tracker = Tracker(profile["mlflow"]["uri"], "Tensor64 N1 Compass" if compass else "Tensor64 N1 control")
        job.publish(tracker, release)


if __name__ == "__main__":
    main()
