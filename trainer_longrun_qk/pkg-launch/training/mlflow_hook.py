"""MLflow tracking for every training.fit run (stock MLflow + Lightning MLFlowLogger).

Default server http://wrx80:5050 (override MLFLOW_TRACKING_URI). If the server is unreachable the run refuses to start
(exit 1) unless T64_MLFLOW_OFFLINE=1, which logs to a local MLflow file store (<output>/mlruns-offline) for `sync_offline.py`.
Mid-run logging failures never stop training; steps.jsonl stays the source and backfill.py re-syncs the gap."""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
import types
import urllib.request
from pathlib import Path

from .artifact_publish import publish
from .identity import sha256_file
from .lineage import validate_lineage

DEFAULT_URI = "http://wrx80:5050"
SITE = "/srv/wNVM/t64/mlflow/site-py312"      # mlflow-skinny 3.18.2 for the sealed venv-train (appended last)
EXPERIMENTS = {"n1-compass": "Tensor64 N1 Compass", "n1-continuation": "Tensor64 N1 continuation",
               "n1-control": "Tensor64 N1 control"}
EVERY = 16
_FAILS = {"n": 0}
MARKER = "tracking-incomplete.json"


def _offline():
    return os.environ.get("T64_MLFLOW_OFFLINE") == "1"


def _import():
    try:
        import mlflow  # noqa: F401
    except ImportError:
        for d in (os.environ.get("T64_MLFLOW_SITE"), SITE, str(Path(__file__).resolve().parents[2] / "mlflow-site")):
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.append(d)
        import mlflow  # noqa: F401
    return mlflow


def uri_for(out: Path) -> str:
    if _offline():
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")   # stock opt-out for the file store (maintenance mode) 
        return "file:" + str((Path(out) / "mlruns-offline").resolve())
    return os.environ.setdefault("MLFLOW_TRACKING_URI", DEFAULT_URI)


def guard(out: Path) -> None:
    """First thing in run(): refuse to start without a reachable tracking server."""
    if int(os.environ.get("RANK", "0")) != 0:
        return
    try:
        _import()
    except ImportError as e:
        raise SystemExit(f"t64 mlflow: mlflow is not importable ({e}); refusing to train untracked. T64_MLFLOW_OFFLINE=1 still needs mlflow installed.")
    if _offline():
        return
    uri = uri_for(out)
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=10) as r:
            if r.status == 200:
                return
            err = f"HTTP {r.status}"
    except Exception as e:      # noqa: BLE001
        err = repr(e)
    raise SystemExit(f"t64 mlflow: tracking server {uri} is unreachable ({err}); refusing to train untracked. "
                     f"Fix the server, or set T64_MLFLOW_OFFLINE=1 to log to a local store and sync later.")


def _tree_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode()); h.update(bytes.fromhex(sha256_file(p)))
    return h.hexdigest()


def _run_name(arm, resolved, stage, attempt):
    env = resolved.get("env", {})
    label = os.environ.get("T64_MLFLOW_RUN_LABEL", "").strip()
    if not label and resolved.get("study") == "s1-reply":
        label = "S1 QA2 · " + ("reply + prompt" if resolved["reply"]["prompt_weight"] else "reply only")
    if not label:
        if env.get("T64_P1") == "1":
            label = "P1"
        elif env.get("T64_M1") == "1" and env.get("T64_PASSES"):
            label = f"M1-{env['T64_PASSES']}P"
        elif env.get("T64_DENSE_ARCH"):
            label = env["T64_DENSE_ARCH"].upper()
        else:
            label = str(resolved.get("study") or "Tensor64")
        comparison = os.environ.get("TENSOR64_COMPARISON")
        if comparison:
            label += f" {comparison}"
        # A treatment can reuse the control's graph without being the control.
        role = os.environ.get("TENSOR64_ROLE") or resolved.get("role")
        label += " treatment" if arm["arm"] == "ctrl" and role == "treatment" else f" {arm['arm']}"
    return f"{label[:120]} · {stage} · attempt {attempt} · {arm['run_id'][:12]}"


def _experiment(client, name, out):
    """Concurrent first arms can both see a missing experiment before Lightning starts."""
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return experiment
    from mlflow.exceptions import MlflowException

    options = {}
    if _offline():
        options["artifact_location"] = "file:" + str((Path(out) / "mlruns-offline-artifacts").resolve())
    try:
        client.create_experiment(name, **options)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        raise RuntimeError(f"MLflow cannot resolve experiment {name!r} after creation")
    return experiment


def start(args, arm: dict, resolved: dict, identity: dict, out: Path, stop: int, world: int, zero: bool):
    """Create/attach the MLflow run before step 1. Returns the Lightning MLFlowLogger (rank 0) or None."""
    lineage = validate_lineage(resolved.get("lineage"))
    if not zero:
        return None
    _import()
    from lightning.pytorch.loggers import MLFlowLogger
    from mlflow.tracking import MlflowClient
    uri = uri_for(out)
    exp = os.environ.get("T64_MLFLOW_EXPERIMENT") or EXPERIMENTS.get(resolved.get("study"), "Tensor64 " + str(resolved.get("study", "runs")))
    stage = "profile" if resolved.get("profile") else f"train{stop}"
    rid = arm["run_id"]
    client = MlflowClient(uri)
    e = _experiment(client, exp, out)
    run_id, attempt = None, 1
    runs = client.search_runs([e.experiment_id], f"tags.`tensor64.run_id` = '{rid}' and tags.`tensor64.stage` = '{stage}' and tags.`tensor64.output` = '{out}'",
                              max_results=50)
    bound = os.environ.get("N1_MLFLOW_RUN_ID")
    for r in runs:
        if r.info.status == "RUNNING" and (not bound or r.info.run_id == bound):
            run_id = r.info.run_id; attempt = int(r.data.tags.get("tensor64.attempt", "1"))
            break
    if bound and run_id is None:
        raise RuntimeError("N1_MLFLOW_RUN_ID is not a running attempt for this stage and output")
    if run_id is None and runs:
        attempt = 1 + max(int(r.data.tags.get("tensor64.attempt", "1")) for r in runs)
    tags = {"tensor64.run_id": rid, "tensor64.stage": stage, "tensor64.attempt": str(attempt), "tensor64.output": str(out),
            "tensor64.slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "tensor64.host": socket.gethostname(),
            "tensor64.pkg_sha256": _tree_sha(), "tensor64.logging": "trainer", "tensor64.offline": str(_offline())}
    if lineage is not None:
        tags.update({"parent_run_id": lineage["parent_run_id"],
                     "lineage_parent_step": str(lineage["parent_step"]),
                     "lineage_parent_checkpoint_sha256": lineage["parent_checkpoint_sha256"]})
    logger_class = MLFlowLogger
    if os.environ.get("N1_CHECK_RELEASE"):
        class ManagedLogger(MLFlowLogger):
            def finalize(self, status="success"):
                # Lightning finalizes a should_stop exit as success before fit returns.
                if status == "success" and getattr(self, "_t64_restarting", False):
                    return self.save()
                return super().finalize(status)

        logger_class = ManagedLogger
    logger = logger_class(experiment_name=exp, run_name=_run_name(arm, resolved, stage, attempt) if run_id is None else None,
                          tracking_uri=uri, tags=tags,
                          run_id=run_id, log_model=False)
    logger.experiment                                             # create the run now, before step 1
    logger._t64_out = Path(out)
    logger._t64_manifests = [str(f.resolve()) for f in (
        Path(args.arm_dir) / "resolved.json", _input_manifest(args, resolved), Path(out) / "identity.json"
    ) if f.is_file()]
    mix = resolved.get("data", {}).get("educational_mix")
    if mix:
        logger._t64_manifests.append(str(Path(mix["path"]) / "manifest.json"))
    _mark(Path(out), logger.run_id, "not finished", manifests=logger._t64_manifests)
    try:                # tags only: Lightning sets them at creation, so a reattached run keeps the old job id without this
        c = logger.experiment
        old = c.get_run(logger.run_id).data.tags
        job, was = tags["tensor64.slurm_job_id"], old.get("tensor64.slurm_job_id", "")
        if run_id is not None and job and job != was:
            prior = old.get("tensor64.prior_slurm_job_ids", "").split() + ([was] if was else [])
            c.set_tag(logger.run_id, "tensor64.prior_slurm_job_ids", " ".join(prior))
            c.set_tag(logger.run_id, "tensor64.slurm_job_id", job)
        c.set_tag(logger.run_id, "tensor64.tracking", "incomplete")     # finish() sets "complete"
        if run_id is not None:      # reattached: not reusable until this invocation finishes
            c.set_tag(logger.run_id, "tensor64.reuse", "excluded: tracking incomplete")
    except Exception as ex:     # noqa: BLE001
        print(f"t64 mlflow: job/tracking tags failed: {ex!r}", file=sys.stderr)
    p = dict(arm=arm["arm"], study=resolved.get("study"), seed=resolved["seed"], updates=resolved["updates"], stop=stop,
             world=world, variant=resolved.get("variant"), graph_id=resolved.get("graph_id"),
             graph_sha=arm["graph_sha"], binding_sha=arm["binding_sha"], resolved_sha=arm["resolved_sha"],
             data_digest=identity.get("data_digest"), engine=identity.get("engine", args.engine), requested_engine=args.engine, kd=str(args.kd) if args.kd else None,
             resume=str(args.resume) if args.resume else None, torch=identity.get("torch"),
             **{k: v for k, v in arm["revision"].items()},
             **{f"reply.{k}": v for k, v in resolved.get("reply", {}).items()},
             **{f"optimizer.{k}": v for k, v in resolved.get("optimizer", {}).items() if not isinstance(v, (dict, list))},
             **{f"data.{k}": v for k, v in resolved.get("data", {}).items() if not isinstance(v, (dict, list))},
             **{f"execution.{k}": v for k, v in resolved.get("execution", {}).items() if not isinstance(v, (dict, list))},
             **{k: v for k, v in resolved.get("env", {}).items()})
    try:
        # Existing attempts have immutable params. The tag also records the
        # effective engine when reattaching a legacy run labelled by request.
        logger.experiment.set_tag(logger.run_id, "tensor64.engine", identity.get("engine", args.engine))
        if run_id is not None:
            p.pop("engine")
        logger.log_hyperparams({k: ("" if v is None else v) for k, v in p.items()})
        c = logger.experiment
        _identity(c, logger.run_id, args, arm, resolved, lineage, reattached=run_id is not None)
        _publish_manifests(logger)
    except Exception as ex:     # noqa: BLE001
        print(f"t64 mlflow: params/artifacts partly missing: {ex!r}", file=sys.stderr)
    print(f"t64 mlflow: run {logger.run_id} in '{exp}' at {uri}", flush=True)
    return logger


def _stage_control(client, experiment, arm_id, stage):
    """A logical training arm can have a different MLflow run at each look."""
    if not re.fullmatch(r"[0-9a-f]{64}", arm_id):
        return None
    runs = client.search_runs([experiment], f"tags.`tensor64.run_id` = '{arm_id}' AND "
                              f"tags.`tensor64.stage` = '{stage}' AND attributes.status = 'FINISHED' "
                              "AND tags.`tensor64.tracking` = 'complete'", max_results=2)
    return runs[0].info.run_id if len(runs) == 1 else None


def _source_receipt_metadata(manifest):
    """Project receipt identities only, leaving paths and payloads in the manifest."""
    sources = json.loads(manifest.read_bytes()).get("source_receipts")
    if not isinstance(sources, dict):
        return {}
    result = {}
    for label, entry in sources.items():
        if not re.fullmatch(r"[A-Za-z0-9_. -]{1,100}", label) or not isinstance(entry, dict):
            continue
        refs = []
        if entry.get("status") == "verified" and isinstance(entry.get("refs"), list):
            for ref in entry["refs"]:
                if not isinstance(ref, dict):
                    continue
                kind, digest = ref.get("kind"), ref.get("sha256")
                if not isinstance(kind, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", kind):
                    continue
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    continue
                binding = "input_path_list" if kind == "known_fact_score" else "input_content_digest"
                safe = dict(kind=kind, sha256=digest, binding=binding)
                identity = ref.get("id")
                if isinstance(identity, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", identity):
                    safe["id"] = identity
                refs.append(safe)
        result[label] = dict(status="verified", refs=refs) if refs else dict(status="unresolved")
    return result


def _input_manifest(args, resolved):
    return Path(args.data) / ("overlay.json" if resolved.get("study") == "s1-reply" else "manifest.json")


def _identity(c, run_id, args, arm, resolved, lineage, *, reattached=False) -> None:
    """Control-reuse tags and the native training dataset input. Role/comparison are set only when declared."""
    tags = {f"tensor64.{k}": os.environ.get(f"TENSOR64_{k.upper()}") or resolved.get(k)
            for k in ("role", "comparison", "control_run_id")}
    control = os.environ.get("TENSOR64_CONTROL_ARM_ID")
    if control:
        tags["tensor64.control_arm_id"] = control
        this = c.get_run(run_id)
        tags["tensor64.control_run_id"] = _stage_control(c, this.info.experiment_id, control,
                                                         this.data.tags["tensor64.stage"])
        if not tags["tensor64.control_run_id"]:
            print("t64 mlflow: no unique completed control at this step, retaining logical link", file=sys.stderr)
    if hasattr(args, "l1"):
        for name in ("model.py", "train.py", "ragged.py", "muon_syrk.py"):
            source = Path(args.l1) / name
            if source.is_file():
                tags[f"tensor64.loaded.{name}.sha256"] = sha256_file(source)
    if tags["tensor64.role"] not in (None, "control", "treatment", "analysis", "diagnostic"):
        print(f"t64 mlflow: unknown role {tags['tensor64.role']!r} not recorded", file=sys.stderr); tags["tensor64.role"] = None
    for key, value in resolved.get("profile", {}).items():
        tags[f"tensor64.profile.{key}"] = value
    tags["tensor64.data_sha"] = arm.get("data_sha") or resolved.get("data_sha") or arm.get("revision", {}).get("data_sha")
    if lineage is not None:
        tags["tensor64.parent_checkpoint_sha256"] = lineage["parent_checkpoint_sha256"]
        tags["tensor64.parent_step"] = str(lineage["parent_step"])
    cont = resolved.get("continuation") or {}
    if cont or "continuation" in str(resolved.get("study", "")):
        tags["tensor64.parent_kind"] = "continuation"
    tags["tensor64.parent_export_sha256"] = cont.get("parent_sha256")
    manifest = _input_manifest(args, resolved)
    reply = resolved.get("study") == "s1-reply"
    if reply:
        tags["tensor64.parent_kind"] = "weights-only"
        tags["tensor64.parent_step"] = str(cont["parent_step"])
        tags["tensor64.parent_mlflow_run_id"] = cont["parent_mlflow_run_id"]
        tags["tensor64.qa_overlay_sha256"] = resolved["data_sha"]
        tags["tensor64.reply.prompt_weight"] = str(resolved["reply"]["prompt_weight"])
    if manifest.exists():
        full = sha256_file(manifest)
        tags["tensor64.manifest_sha256"] = full
        chat = resolved.get("study") == "n1-chat"
        data = resolved.get("data", {})
        qa = data.get("qa_overlay_sha256")
        from n1data.matched import PACKING as MATCHED
        matched = data.get("packing") == MATCHED
        mix = data.get("educational_mix")
        existing = c.get_run(run_id).inputs if (chat or qa or reply or matched or mix) and reattached else None
        inputs = [(manifest, full, "Tensor64 N1 chat pack" if chat else Path(args.data).name)]
        if mix:
            tags["tensor64.educational_mix_sha256"] = mix["manifest_sha256"]
            inputs.append((Path(mix["path"]) / "manifest.json", mix["manifest_sha256"],
                           "Tensor64 Compass FineWeb to Cosmopedia row substitutions"))
        if matched:
            tags["tensor64.tokenizer"] = data["tokenizer"]
            tags["tensor64.tokenizer_sha256"] = data["tokenizer_sha256"]
            label = "Tensor64 S1 matched text"
            inputs = [(manifest, full, label)]
            if prefix := data.get("prefix"):
                inputs.insert(0, (Path(prefix["path"]) / "manifest.json", prefix["manifest_sha256"], label))
        if reply:
            if full != resolved["data_sha"]:
                raise ValueError("Screened reply manifest changed")
            inputs = [(manifest, full, "Tensor64 one-pass English replies")]
        if qa:
            overlay = Path(data["splice"]["overlay"]) / "overlay.json"
            if sha256_file(overlay) != qa:
                raise ValueError("Reply overlay manifest changed")
            tags["tensor64.qa_overlay_sha256"] = qa
            stats = json.loads(overlay.read_bytes()).get("sources", {}).get("qa", {}).get("whole", {})
            label = "Tensor64 one-pass English replies"
            if "openthink" in stats:
                label = "Tensor64 OpenThink English replies"
                tags["tensor64.openthink.jsonl_sha256"] = stats["jsonl_sha256"]
                tags["tensor64.openthink.mix"] = json.dumps(stats["openthink"], separators=(",", ":"))
            inputs.append((overlay, qa, label))
        # Keep the dataset entry already attached to a resumed chat run, including the legacy name.
        for manifest, full, name in inputs:
            if existing and any(item.dataset.digest == full[:32] for item in existing.dataset_inputs):
                continue
            from mlflow.entities import Dataset, DatasetInput, InputTag
            input_tags = [InputTag("mlflow.data.context", "training"), InputTag("tensor64.manifest_sha256", full)]
            receipts = _source_receipt_metadata(manifest) if chat else {}
            if receipts:
                input_tags.append(InputTag("tensor64.source_receipts", json.dumps(receipts, separators=(",", ":"))))
            c.log_inputs(run_id, datasets=[DatasetInput(      # server digest column is 36 chars
                Dataset(name=name, digest=full[:32], source_type="local", source=json.dumps({"uri": str(manifest)})),
                tags=input_tags)])
    for k, v in tags.items():
        if v:
            c.set_tag(run_id, k, str(v))


def _reuse(run) -> str:
    """'verified' only from what the server reads back; otherwise why this run must not be reused as a control."""
    t, p = run.data.tags, run.data.params
    why = []
    if t.get("tensor64.role") not in ("control", "treatment"):   # declared, never inferred from the arm name
        why.append("role is not a declared control or treatment")
    if not t.get("tensor64.comparison"):
        why.append("no comparison")
    if t.get("tensor64.parent_kind") == "continuation" and not t.get("tensor64.parent_export_sha256"):
        why.append("no parent_export_sha256")
    if t.get("parent_run_id"):
        why += [f"no {k}" for k in ("parent_checkpoint_sha256", "parent_step") if not t.get(f"tensor64.{k}")]
    if t.get("tensor64.receipt_status") not in ("complete", "partial"):
        why.append("receipt status")
    if not p.get("stop") or t.get("tensor64.receipt_step") != p["stop"]:
        why.append("short of requested stop")
    if any("smoke" in str(p.get(k, "")).lower() for k in ("arm", "study", "variant")):
        why.append("smoke")
    if t.get("tensor64.offline") == "True":
        why.append("offline")
    why += [f"no {k}" for k in ("receipt_export_sha256", "data_sha", "manifest_sha256") if not t.get(f"tensor64.{k}")]
    for key in ("manifest_sha256", "educational_mix_sha256"):
        full = t.get("tensor64." + key)
        if full and not any(d.dataset.digest == full[:32]
                        and {x.key: x.value for x in d.tags}.get("mlflow.data.context") == "training"
                        and {x.key: x.value for x in d.tags}.get("tensor64.manifest_sha256") == full
                        for d in (run.inputs.dataset_inputs if run.inputs else [])):
            why.append("dataset input does not match " + key.removesuffix("_sha256"))
    why += [f"no {k}" for k in ("graph_sha", "binding_sha", "resolved_sha", "seed") if not p.get(k)]
    return "excluded: " + ", ".join(why) if why else "verified"


def log_step(logger, record: dict) -> None:
    step = int(record["step"])
    try:
        logger.log_metrics({k: float(record[k]) for k in ("loss", "grad_norm", "lr", "seconds", "targets_per_second",
                                                           "peak_bytes", "peak_reserved_bytes", "valid_targets", "live_inputs",
                                                           "reply_ce", "reply_targets", "prompt_targets",
                                                           "pkm_use1", "pkm_usek", "pkm_eff1", "pkm_read_ratio",
                                                           "pkm_use1_deep", "pkm_usek_deep", "pkm_eff1_deep", "pkm_read_ratio_deep")
                            if record.get(k) is not None}, step=step)
    except Exception as ex:     # noqa: BLE001
        _FAILS["n"] += 1
        if _FAILS["n"] in (1, 10, 100):
            print(f"t64 mlflow: metric logging failed ({_FAILS['n']}x): {ex!r}; steps.jsonl is intact, backfill.py re-syncs", file=sys.stderr, flush=True)


def due(step: int, stop: int) -> bool:
    return step % EVERY == 0 or step == stop


def _publish_manifests(logger):
    sources = getattr(logger, "_t64_manifests", None)
    if sources is None:  # Existing recovery markers carry only the run ID.
        publish(logger.experiment, logger.run_id, ["manifest"])
        return
    sizes = {}
    for source in sources:
        f = Path(source)
        # Compass and its row substitutions each have their own manifest.json.
        directory = "manifest/educational-mix" if f"manifest/{f.name}" in sizes else "manifest"
        sizes[f"{directory}/{f.name}"] = f.stat().st_size
        logger.experiment.log_artifact(logger.run_id, source, directory)
    publish(logger.experiment, logger.run_id, list(sizes), sizes=sizes)


def finish_profile(logger, folder: Path, summary: dict):
    """Publish a diagnostic without issuing a training receipt or a reusable control."""
    c, rid = logger.experiment, logger.run_id
    sizes = {}
    for name in ("summary.json", "summary.md", "trace.json.gz", "smi.csv"):
        sizes[f"profile/{name}"] = (folder / name).stat().st_size
        c.log_artifact(rid, str(folder / name), "profile")
    c.set_tag(rid, "tensor64.profile", "profile_training.py")
    c.set_tag(rid, "tensor64.reuse", "excluded: profiling run")
    c.log_metric(rid, "profile_seconds_per_update", summary["seconds_per_update"]["clean"])
    c.log_metric(rid, "profile_tokens_per_second", summary["tokens_per_second_clean"])
    if "runtime" in summary:
        c.log_metric(rid, "profile_clean_targets_per_s", summary["clean_targets_per_s"])
        c.log_metric(rid, "profile_peak_allocated_bytes", summary["peak_allocated_bytes"])
        c.set_tag(rid, "tensor64.profile.muon", summary["effective_muon"])
        c.set_tag(rid, "tensor64.profile.requested_layout", summary["requested_layout"])
        c.set_tag(rid, "tensor64.profile.layout", summary["runtime"]["layout"])
        c.set_tag(rid, "tensor64.profile.syrk_loaded", str(summary["runtime"]["syrk_loaded"]))
    _publish_manifests(logger)
    publish(c, rid, list(sizes), sizes=sizes)
    c.set_tag(rid, "tensor64.tracking", "complete")
    (logger._t64_out / MARKER).unlink(missing_ok=True)


def log_profile_pair(output: Path, result: dict, kernel=None):
    """Attach the pair to its candidate without a third run or a new scheduler."""
    mlflow = _import()
    client = mlflow.tracking.MlflowClient(tracking_uri=uri_for(output))
    run = result["candidate"]["mlflow_run_id"]
    client.set_tag(run, "tensor64.control_run_id", result["control"]["mlflow_run_id"])
    client.log_dict(run, result, "profile/paired.json")
    if kernel:
        client.log_artifact(run, str(kernel), "profile")
    publish(client, run, ["profile/paired.json"] + ([f"profile/{Path(kernel).name}"] if kernel else []))


def finish(logger, receipt: dict) -> bool:
    try:
        c = logger.experiment
        for k in ("status", "step", "export_sha256", "model_state_sha256", "seconds"):
            if k in receipt:
                c.set_tag(logger.run_id, f"tensor64.receipt_{k}", str(receipt[k])[:200])
        c.log_metric(logger.run_id, "final_loss", receipt["losses"][-1]["loss"], step=receipt["step"])
        if "reply" in receipt:
            for k in ("reply_ce", "reply_targets", "prompt_targets"):
                c.log_metric(logger.run_id, "pass_" + k, receipt["reply"][k], step=receipt["step"])
        _publish_manifests(logger)
        c.set_tag(logger.run_id, "tensor64.tracking", "complete")
        c.set_tag(logger.run_id, "tensor64.reuse", _reuse(c.get_run(logger.run_id)))     # last: "verified" implies complete
    except Exception as ex:     # noqa: BLE001
        _incomplete(logger, ex)
        return False
    out = getattr(logger, "_t64_out", None)
    if out is not None:
        (out / MARKER).unlink(missing_ok=True)
    return True


def _incomplete(logger, ex) -> None:
    """Training is done and must not be rerun: leave a local marker next to receipt.json and say so loudly."""
    out = getattr(logger, "_t64_out", None)
    print(f"t64 mlflow: TRACKING INCOMPLETE for run {logger.run_id}: {ex!r}. Do not retrain. Recover with: "
          f"python -m training.mlflow_hook {out}", file=sys.stderr, flush=True)
    if out is not None:
        _mark(out, logger.run_id, repr(ex), manifests=getattr(logger, "_t64_manifests", None))


def _mark(out: Path, run_id: str, error: str, *, manifests=None) -> None:
    try:
        tmp = out / (MARKER + ".tmp")
        tmp.write_text(json.dumps(dict(run_id=run_id, tracking_uri=uri_for(out), error=error,
                                       manifests=manifests)) + "\n")
        os.replace(tmp, out / MARKER)
    except OSError as e:
        print(f"t64 mlflow: could not write {out / MARKER}: {e!r}", file=sys.stderr)


def recover(out: Path) -> bool:
    """Replay the saved receipt or profile onto the original run."""
    out = Path(out)
    mark = json.loads((out / MARKER).read_text())
    summary = out.parent / "summary.json"
    if not (out / "receipt.json").exists() and not summary.exists():
        print(f"t64 mlflow: {out} has no receipt.json (training did not finish); nothing to replay", file=sys.stderr)
        return False
    _import()
    from mlflow.tracking import MlflowClient
    c = MlflowClient(mark["tracking_uri"])
    logger = types.SimpleNamespace(experiment=c, run_id=mark["run_id"], _t64_out=out,
                                   _t64_manifests=mark.get("manifests"))
    if (out / "receipt.json").exists():
        ok = finish(logger, json.loads((out / "receipt.json").read_text()))
    else:
        record = json.loads(summary.read_text())
        if record.get("mlflow_run_id") != logger.run_id:
            raise ValueError("Profile summary belongs to another run")
        finish_profile(logger, out.parent, record)
        ok = True
    if ok and c.get_run(mark["run_id"]).info.status == "RUNNING":
        c.set_terminated(mark["run_id"], status="FINISHED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if recover(Path(sys.argv[1])) else 1)
