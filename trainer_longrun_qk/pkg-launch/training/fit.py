"""Production single-GPU Lightning entry point for full N1.

    python -m training.fit --arm-dir DIR --output DIR --l1 DIR --data DIR [--stop-after N] [--resume PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from .identity import atomic_json, check_arm, check_data, sha256_file, steady_summary
from . import schedule as schedule_module
from .lineage import check_lineage_identity, validate_lineage
from .trace import lines as trace_lines, local_start

_LOADED = {}


def parser():
    p = argparse.ArgumentParser(prog="python -m training.fit", description=__doc__)
    p.add_argument("--arm-dir", required=True, type=Path, help="Folder with model.keras.json and resolved.json")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--l1", required=True, type=Path, help="Pinned trainer l1 package directory")
    p.add_argument("--data", required=True, type=Path, help="Packed data folder with manifest.json and train.npy")
    p.add_argument("--stop-after", type=int, help="Stop after this absolute update number (default: all updates)")
    p.add_argument("--resume", type=Path, help="Lightning checkpoint to continue from")
    p.add_argument("--pinned-parent", action="store_true", help="Use the declared lineage checkpoint at its actual path")
    p.add_argument("--engine", choices=("keras", "fx"), default="keras")
    p.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--expect-run-id")
    p.add_argument("--expect-graph-sha", help="Expected sha256 of the Keras JSON bytes")
    p.add_argument("--expect-binding-sha", help="Expected sha256 of graph bytes + resolved.json bytes")
    p.add_argument("--expect-data-digest", help="Expected data manifest sha256")
    p.add_argument("--kd", type=Path, help="Compass KD adapter config (JSON, version compass-kd1); omit for plain CE")
    p.add_argument("--world", type=int, choices=(1, 2), default=1, help="Data-parallel ranks (torch.distributed.run). Not part of the run identity: a world-1 checkpoint resumes at world 2 and back")
    p.add_argument("--skip-data-hash", action="store_true", help="Skip hashing train.npy (shape checks remain)")
    return p


def load_trainer(l1: Path, env: dict, cpu: bool, *, trainer_commit=None):
    """Pin T64_* before the trainer imports. One configuration per process."""
    from n1stack.manifest import (
        DENSE_DISTRIBUTED, DENSE_MODEL, DENSE_TRAIN,
        M1_MODEL, M1_TRAIN, P1_DEPTH_MODEL, P1_DEPTH_PKM, P1_MODEL, P1_PKM, P1_TRAIN, RATE_COMMIT, S1_MODEL, S2_MODEL, S34_MODEL,
        S1_VOCAB_MODEL, S1_REFINED_MODELS, verify_manifest, verify_sources,
    )

    l1 = Path(l1).resolve()
    key = (str(l1), tuple(sorted(env.items())), cpu, trainer_commit == RATE_COMMIT)
    if _LOADED.get("key") == key:
        return _LOADED["lib"]
    if _LOADED or l1.name + ".model" in sys.modules:
        raise RuntimeError("Trainer already imported with a different configuration; use a fresh process")
    pins = verify_sources(l1, trainer_commit=trainer_commit)
    model_pin = pins["model.py"]
    if env.get("T64_S1_REFINEMENT") and model_pin not in S1_REFINED_MODELS:
        raise ValueError("Trainer source predates the S1 refinements")
    if "T64_VOCAB_SIZE" in env and model_pin not in (S1_VOCAB_MODEL, *S1_REFINED_MODELS):
        raise ValueError("Trainer source predates the S1 tokenizer comparison")
    dense_sources = (DENSE_MODEL, S1_MODEL, S2_MODEL, S34_MODEL, S1_VOCAB_MODEL, *S1_REFINED_MODELS)
    if arch := env.get("T64_DENSE_ARCH"):
        supported = {"h1": dense_sources, "k1": dense_sources, "s1": dense_sources[1:],
                     "s2": dense_sources[2:], "s3": dense_sources[3:], "s4": dense_sources[3:]}
        if model_pin not in supported.get(arch, ()):
            raise ValueError(f"Trainer source does not support architecture {arch!r}")
        for name, digest in (("train.py", DENSE_TRAIN), ("distributed.py", DENSE_DISTRIBUTED)):
            pins[name] = verify_manifest(l1 / name, digest)
    if env.get("T64_M1") == "1":
        if model_pin not in (M1_MODEL, P1_MODEL, P1_DEPTH_MODEL, *dense_sources):
            raise ValueError("T64_M1 needs an M1-capable trainer source")
        train_pin = DENSE_TRAIN if model_pin in dense_sources else P1_TRAIN if model_pin == P1_MODEL else M1_TRAIN
        pins["train.py"] = verify_manifest(l1 / "train.py", train_pin)
    if env.get("T64_P1") == "1":
        if model_pin not in (P1_MODEL, P1_DEPTH_MODEL, *dense_sources):
            raise ValueError("T64_P1 needs a P1-capable trainer source")
        train_pin = DENSE_TRAIN if model_pin in dense_sources else P1_TRAIN if model_pin == P1_MODEL else M1_TRAIN
        pins["train.py"] = verify_manifest(l1 / "train.py", train_pin)
        pins["pkm.py"] = verify_manifest(l1 / "pkm.py", P1_PKM if pins["model.py"] == P1_MODEL else P1_DEPTH_PKM)
    for name in tuple(os.environ):
        if name.startswith("T64_") and not name.startswith("T64_MLFLOW_"):  # keep deployment settings
            del os.environ[name]
    os.environ.update(env)
    os.environ["KERAS_BACKEND"] = "torch"
    if cpu:
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
    sys.path.insert(0, str(l1.parent))
    pkg = l1.name
    lib = SimpleNamespace(**{n: import_module(f"{pkg}.{n}") for n in ("model", "train", "distributed", "recipe_flags")})
    lib.schedule = schedule_module
    if Path(lib.model.__file__).resolve() != l1 / "model.py":
        raise RuntimeError("Wrong trainer implementation")
    lib.pins = pins
    _LOADED.update(key=key, lib=lib)
    return lib


def learning_schedule(lib, resolved, lineage=None):
    """Normalize the resolved arm schedule through the local adapter.

    ``lib`` is kept for call compatibility; the Megatron-Core adapter is local
    to pkg2 and replaces the pinned l1 schedule.py LR math.
    """
    o = resolved["optimizer"]
    if lineage is None and resolved.get("lineage") is not None:
        lineage = validate_lineage(resolved.get("lineage"))
    spec = dict(kind=o["schedule"], lr=o["lr"], start_step=o["start_step"],
                updates=resolved["updates"], warmup=o["warmup"])
    if "lr_final" in o:
        spec["lr_final"] = o["lr_final"]
    tail = lineage.get("schedule_tail") if lineage else None
    return schedule_module.normalize(spec, schedule_tail=tail)


def execution_path(lib, requested, *, chat=False):
    """The older graph is a binding, even when the forward is native."""
    reasons = [] if chat else [name for name, on in (
        ("T64_ENGRAM_SITE2", lib.distributed.RF.ENGRAM_SITE2),
        ("T64_TOPK", lib.model.TOPK != 32),
        ("T64_ATTN_GATE", getattr(lib.model, "ATTN_GATE", False)),
        ("T64_M1", getattr(lib.model, "M1", False)),
        ("T64_P1", getattr(lib.model, "P1", False)),
        ("T64_DENSE_ARCH", getattr(lib.model, "DENSE_ARCH", "")),
    ) if on]
    return ("native" if reasons else requested), reasons


def run(args, *, chat=None, callbacks=(), diagnostic_updates=None) -> dict | None:
    cpu = args.accelerator == "cpu"
    from . import mlflow_hook
    mlflow_hook.guard(args.output)   # refuse to train untracked (T64_MLFLOW_OFFLINE=1 to log locally)
    arm = check_arm(args.arm_dir, args.expect_run_id)
    resolved = arm["resolved"]
    lineage = validate_lineage(resolved.get("lineage"))
    if resolved["env"].get("T64_ATTN_GATE_START") == "graft" and lineage is None:
        raise ValueError("A gate graft needs a lineage parent")
    schedule_spec = learning_schedule(None, resolved, lineage)
    if args.expect_graph_sha and args.expect_graph_sha != arm["graph_sha"]:
        raise ValueError("graph_sha differs from --expect-graph-sha")
    if args.expect_binding_sha and args.expect_binding_sha != arm["binding_sha"]:
        raise ValueError("binding_sha differs from --expect-binding-sha")
    reply = resolved.get("study") == "s1-reply"
    if reply or resolved["arm"] in ("chat16", "chat8"):
        if chat is None or chat.run_id != arm["run_id"] or args.engine != "keras":
            raise ValueError("Run chat through its resolved study stage")
        if reply and (args.world != 1 or args.kd or lineage or args.resume or
                      resolved["env"].get("T64_DENSE_ARCH") != "s1"):
            raise ValueError("S1 reply studies start from weights on a single GPU")
        data_facts = chat.facts
    else:
        if chat is not None:
            raise ValueError("Unexpected chat data for this graph")
        data_facts = check_data(args.data, resolved, full_hash=not args.skip_data_hash)
    data_digest = data_facts.get("data_digest", data_facts["manifest_sha"])
    if args.expect_data_digest and args.expect_data_digest != data_digest:
        raise ValueError("data manifest digest differs from --expect-data-digest")
    updates = resolved["updates"]
    stop = args.stop_after if args.stop_after is not None else updates
    if not 1 <= stop <= updates:
        raise ValueError("--stop-after must be between 1 and the resolved update count")
    if resolved["execution"]["world"] != 1:
        raise ValueError("resolved.json must say world 1; the rank count is the --world flag")
    world = args.world
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if int(os.environ.get("WORLD_SIZE", "1")) != world:
        raise ValueError("--world differs from WORLD_SIZE (launch with python -m torch.distributed.run --nproc_per_node=W)")
    zero = rank == 0
    if world > 1:
        if args.kd is not None or args.accelerator != "gpu":
            raise ValueError("world > 1 supports plain CE on GPU only")
        if resolved["data"]["global_rows"] != resolved["data"]["micro_rows"] * world:
            raise ValueError("global rows must equal micro rows times world")

    from n1data import matched
    from n1data.megatron import PACKING
    from .recovery import RollingRecovery, recover_terminal_publication
    packing = resolved["data"].get("packing")
    native = packing in (PACKING, matched.PACKING)
    if packing == matched.PACKING and (stop > resolved["looks"][-1] or chat is not None
            or (args.kd is not None) != (resolved.get("variant") == "klm-kd")):
        raise ValueError("Expected the declared matched S1 objective through the planned stop only")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (not native and args.resume is None
            and (any((out / "checkpoints").glob("*.ckpt")) if (out / "checkpoints").is_dir() else False)):
        raise RuntimeError("Output already holds checkpoints; pass --resume")

    recovery = None
    resume = args.resume
    pinned = getattr(args, "pinned_parent", False)
    if pinned and (not native or resume is None or lineage is None):
        raise ValueError("--pinned-parent requires native packing and declared checkpoint lineage")
    if diagnostic_updates is not None:
        if (not pinned or not callbacks or type(diagnostic_updates) is not int or diagnostic_updates <= 0
                or lineage["parent_step"] + diagnostic_updates >= stop):
            raise ValueError("A resumed diagnostic needs a pinned parent and a stopping callback before the stage end")

    lib = load_trainer(args.l1, resolved["env"], cpu, trainer_commit=resolved["model"]["commit"])
    if lib.distributed.RF.ENGRAM_LR != float(resolved["env"].get("T64_ENGRAM_LR", "1.0")):
        raise RuntimeError("Sparse optimizer rate differs from the issued recipe")
    import lightning.pytorch as pl
    import numpy as np
    import torch
    from n1stack.blocks import executable
    from .module import FullN1, state_digest
    from .recipe import dense_sparse_split, group_table

    engine, reasons = execution_path(lib, args.engine, chat=chat is not None and not reply)
    if reply:
        from n1stack.manifest import REPLY_DISTRIBUTED, SELECTION_DISTRIBUTED
        pin = lib.pins.get("distributed.py")
        if engine != "native" or pin not in (REPLY_DISTRIBUTED, SELECTION_DISTRIBUTED):
            raise ValueError("S1 reply training requires the native reply-aware ranked_step")
        rank_keys = resolved["data"].get("practice_mode") == "rank"
        if chat.rows.shape[1] != (6 if rank_keys else 5) or (rank_keys and pin != SELECTION_DISTRIBUTED):
            raise ValueError("Selection objective and training rows must agree")
    if resolved["env"].get("T64_ATTN_GATE") == "head" and not getattr(lib.model, "ATTN_GATE", False):
        raise ValueError("Requested head gate is absent from the loaded model")
    identity = dict(run_id=arm["run_id"], arm=arm["arm"], graph_sha=arm["graph_sha"],
                    binding_sha=arm["binding_sha"], resolved_sha=arm["resolved_sha"], **arm["revision"],
                    data_digest=data_digest, seed=resolved["seed"],
                    torch=str(torch.__version__), engine=engine, requested_engine=args.engine, sources=lib.pins)
    if lineage is not None:
        identity["lineage"] = lineage
        identity["schedule"] = schedule_spec
    if reply:
        identity["reply"] = resolved["reply"]
        identity["schedule"] = schedule_spec
    kd = None
    if args.kd is not None:
        from .kd_adapter import KDConfig, KDStep
        kd = KDStep(KDConfig.load(args.kd), context=resolved["data"]["context"],
                    global_rows=resolved["data"]["global_rows"], 
                    data_manifest_sha=data_facts["manifest_sha"], data_train_sha=data_facts["train_sha"],
                    min_rows=stop * resolved["data"]["global_rows"])
        identity["kd"] = kd.identity()
    from .kd_adapter import check_resolved_distillation
    check_resolved_distillation(resolved, kd)
    identity_file = out / "identity.json"
    if identity_file.exists():
        check_lineage_identity(json.loads(identity_file.read_text())["identity"], identity, None)
    if native:
        terminal = recover_terminal_publication(
            out, step=stop, run_id=arm["run_id"], resolved_sha=arm["resolved_sha"],
            data_digest=data_digest)
        if terminal["status"] == "published":
            return terminal["receipt"]
        recovery = RollingRecovery(out, resolved, stop, args.resume, pinned=pinned)
        resume = recovery.resume
        trace = out / "steps.jsonl"
        if recovery.loaded is None and trace.is_file():
            with trace.open("rb") as stream:
                done = local_start(trace) + sum(1 for _ in stream)
            if done > recovery.stage["start"] + recovery.every:     # trained past a save that is not there
                raise RuntimeError(f"trace has {done} updates but no recovery point under {recovery.root}")
    receipt_file = out / "receipt.json"
    if zero:
        receipt_file.unlink(missing_ok=True)   # a receipt only describes the invocation that finished
    if zero: atomic_json(identity_file, dict(identity=identity, native_reasons=reasons, data=data_facts, args=dict(
        stop_after=stop, resume=str(args.resume) if args.resume else None, accelerator=args.accelerator),
        versions=dict(torch=str(torch.__version__), lightning=pl.__version__)))

    tracker = mlflow_hook.start(args, arm, resolved, identity, out, stop, int(os.environ.get("WORLD_SIZE", "1")),
                                int(os.environ.get("RANK", "0")) == 0)
    device = torch.device("cpu") if cpu else torch.device("cuda", local)
    if not cpu:
        torch.cuda.set_device(device)
    torch.manual_seed(resolved["seed"])
    base = lib.model.R1(gqa=True, grouped=True, backend="torch").to(device)
    base.qat = None
    if chat is not None and resume is None:
        chat.initialize(base)
    dense, sparse, params = lib.train.optimizers(base)
    if reasons and zero:
        print(json.dumps(dict(event="native_forward", because=reasons)), flush=True)
    net_graph = None if reasons else executable(arm["graph"].decode(), base, engine)

    groups = group_table(base, dense, sparse)
    if zero: atomic_json(identity_file, dict(json.loads(identity_file.read_text()), param_groups=groups,
                                    param_split=dense_sparse_split(groups)))
    if kd is not None and kd.on:
        if packing == matched.PACKING:
            v = matched.vocabulary(resolved)
            if (kd.config.packing != packing or kd.config.tokenizer_sha256 != v.sha256
                    or kd.config.vocab != v.size or lib.model.VOCAB != v.size
                    or kd.cache.rows != 256 * 64 or kd.cache.topk != 32):
                raise ValueError("KD must use the same assigned KLM IDs and the first 256 batches")
        elif kd.config.vocab != base.embedding.num_embeddings:
            raise ValueError("KD config vocab differs from the model embedding")
    info = resolved["data"]
    splice = info.get("splice")
    base_dir = Path(splice["base"]) if splice is not None else args.data
    from n1data import indexed
    if chat is not None:
        data = chat.rows
    elif packing == matched.PACKING:
        data = matched.MatchedRows(base_dir, info["tokenizer"], data_facts["rows"], info.get("prefix"),
                                   join_contiguous=info.get("join_contiguous", False),
                                   repeat_rows=info.get("repeat_rows", 0))
    elif info.get("packing") == indexed.PACKING:
        # One private native index per training invocation. A stale cache cannot
        # silently change the sequence after restart.
        import tempfile
        cache = tempfile.TemporaryDirectory(dir=out, prefix=".mcore-")
        try:
            data = indexed.open_rows(base_dir, info, Path(cache.name))
        finally:
            # The Linux-only reader already owns its memory mappings.
            cache.cleanup()
    else:
        data = np.load(base_dir / "train.npy", mmap_mode="r", allow_pickle=False)
    if splice is not None:
        from .lineage import load_splice
        data = load_splice(data, splice)
    rows, micro = info["global_rows"], info["micro_rows"]
    # Graph and native forward must agree on the first real rows before the graph replaces it.
    if net_graph is not None:
        probe = np.array(data[:micro])
        x, _, seg, pos, _ = torch.as_tensor(probe, device=device, dtype=torch.long).unbind(1)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            ref, counts = base(x, seg, pos)
            got, loads = net_graph(x, seg, pos)
        if not (torch.equal(ref, got) and torch.equal(counts, loads)):
            raise RuntimeError("Executable graph differs from the native forward")
        base.forward = net_graph.forward
        object.__setattr__(base, "_n1_graph", net_graph)   # keep alive, outside the module registry

    module = FullN1(base=base, dense=dense, sparse=sparse, params=params, lib=lib, data=data,
                    rows=rows, micro=micro, schedule=schedule_spec,
                    identity=identity, output=out,
                    export_meta=dict(run_id=arm["run_id"], graph_sha=arm["graph_sha"],
                                     binding_sha=arm["binding_sha"], env=dict(resolved["env"]), **arm["revision"]),
                    checkpoint_every=resolved["execution"]["checkpoint_every"], stop_at=stop,
                    updates=updates, resume_path=resume, kd=kd, recovery=recovery,
                    lineage=lineage, diagnostic_end=(lineage["parent_step"] + diagnostic_updates
                                                     if diagnostic_updates is not None else None))
    if resume is None and local_start(out / "steps.jsonl"):
        raise RuntimeError("A trace with a parent requires a checkpoint")
    if resume is None and zero:
        (out / "steps.jsonl").write_text("")
    strategy = "auto"
    if world > 1:
        from .strategy import SealedReducerDDP
        strategy = SealedReducerDDP(process_group_backend=os.environ.get("T64_DDP_BACKEND", "nccl"))
    trainer = pl.Trainer(accelerator="cpu" if cpu else "gpu", devices=world, strategy=strategy, max_epochs=1,
                         precision="32-true", callbacks=list(callbacks), logger=tracker or False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False,
                         num_sanity_val_steps=0, limit_val_batches=0, use_distributed_sampler=False)
    started = time.time()
    trainer.fit(module, ckpt_path=str(resume) if resume else None, weights_only=False)
    if module.release_requested:
        # The wrapper reissues the same stage and original --resume argument.
        # RollingRecovery selects the new active checkpoint on the next start.
        if zero:
            print(f"N1 managed restart at step {module.progress['step']}", flush=True)
        raise SystemExit(75)
    if not zero or (callbacks and trainer.should_stop and module.progress["step"] < stop):
        return None
    p = module.progress
    if p["step"] != stop or module.last_checkpoint is None:
        raise RuntimeError(f"Run ended at update {p['step']}, expected {stop}")
    rows = [json.loads(line) for line in trace_lines(out / "steps.jsonl", stop, exact=True)]
    losses = [dict(step=r["step"], loss=r["loss"], grad_norm=r["grad_norm"]) for r in rows]
    receipt = dict(
        status="complete" if stop == updates else "partial", step=p["step"], updates=updates,
        run_id=arm["run_id"], graph_sha=arm["graph_sha"], binding_sha=arm["binding_sha"],
        resolved_sha=arm["resolved_sha"], **arm["revision"], data_digest=data_digest, arm=arm["arm"],
        engine=engine, requested_engine=args.engine, native_reasons=reasons,
        progress=[int(p["cursor"]), int(p["step"]), int(p["live"]), int(p["supervised"])],
        losses=losses, lightning_ckpt=str(module.last_checkpoint), export=str(module.last_export),
        export_sha256=module.last_export_sha, model_state_sha256=state_digest(base, sparse),
        checkpoint_bytes=module.last_checkpoint.stat().st_size,
        versions=dict(torch=str(torch.__version__), lightning=pl.__version__),
        seconds=time.time() - started, param_groups=groups, param_split=dense_sparse_split(groups),
        steady=steady_summary(rows), restart=module.stage_restart(), rng=module.rng_digests(),
        **({"recovery": dict(resumed=module.restart, trace_sha256=recovery.loaded["trace_sha256"],
                              stage=recovery.stage)} if recovery and recovery.loaded else {}),
        **({"kd": kd.identity()} if kd else {}))
    if splice is not None:
        # The committed cursor is exclusive, including any inherited prefix.
        receipt["overlay_rows"] = int(data.overlay_positions.searchsorted(p["cursor"], side="left"))
    if "educational_mix" in info:
        receipt["educational_mix"] = dict(manifest_sha256=data_digest,
                                         replaced_rows=sum(i < p["cursor"] for i in data.substitutions))
    if packing == matched.PACKING:
        receipt["matched"] = dict(tokenizer=info["tokenizer"], tokenizer_sha256=info["tokenizer_sha256"],
                                  files=data_facts["files"], stream_sha256=data_facts["stream_sha256"],
                                  prefix=info.get("prefix"), next_row=int(p["cursor"]), next_update=stop + 1,
                                  next_batch_sha256=module.next_batch_digest(p["cursor"]))
        if info.get("join_contiguous"):
            receipt["matched"]["join_contiguous"] = True
        if info.get("repeat_rows"):
            receipt["matched"].update(physical_rows=data_facts["rows"],
                                      repeated_rows=max(0, int(p["cursor"]) - data_facts["rows"]))
    if chat is not None:
        receipt.update(panel_sha256=resolved["data"]["panel_sha256"], mlflow_run_id=tracker.run_id)
    if reply:
        reply_count = sum(r["reply_targets"] for r in rows)
        prompt_count = sum(r["prompt_targets"] for r in rows)
        receipt["reply"] = dict(resolved["reply"], reply_targets=reply_count, prompt_targets=prompt_count,
                                reply_ce=sum(r["reply_ce"] * r["reply_targets"] for r in rows) / reply_count,
                                parent_export_sha256=resolved["continuation"]["parent_sha256"])
    atomic_json(receipt_file, receipt)
    if recovery:
        recovery.retire()
    if tracker is not None:
        mlflow_hook.finish(tracker, receipt)
    return receipt


def main(argv=None):
    args = parser().parse_args(argv)
    if args.accelerator == "cpu":
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
    receipt = run(args)
    if receipt is None:
        return
    print(json.dumps({k: receipt[k] for k in ("status", "step", "run_id", "lightning_ckpt", "export")}))


if __name__ == "__main__":
    main()
