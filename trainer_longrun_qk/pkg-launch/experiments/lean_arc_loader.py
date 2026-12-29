"""Load one frozen lean model for the independent ARC validation evaluator."""

import json
from functools import cache
from pathlib import Path
from subprocess import check_output
from types import ModuleType, SimpleNamespace

import torch


FLUX = Path("/mnt/d/t64")
ORIGINAL = FLUX / "haidass-16384-20261228"
GROUPED = FLUX / "h12kv4-lean-16384-20261228"
WRX = Path("/srv/wNVM/t64")
WRX_PARENTS = {
    "h12kv4": "4b839be69cabf33cb856ac385e165acb91efe5ba1364eb3c872c64f072256bf6",
    "haidass": "c5154e5a0adafb1c2ba883b032036d25af784204119dc9e8f708291d9cca9f22",
}
WRX_JOBS = {1182: ("h12kv4", False), 1183: ("haidass", False),
            1205: ("h12kv4", True), 1206: ("haidass", True)}
SHORT_JOBS = {"haidass": 1261, "h12kv4": 1262}
CHECKPOINTS = {
    1261: ("haidass", FLUX / "haidass-lean-short-20261228/reply.pt", ORIGINAL, 10),
    1262: ("h12kv4", FLUX / "h12kv4-lean-short-20261228/reply.pt", GROUPED, 9),
    1135: ("off", ORIGINAL / "off.pt", None, None),
    1181: ("h12kv4", GROUPED / "h12kv4.pt", None, None),
    1204: ("h12kv4", FLUX / "h12kv4-lean-reply-20261228/reply.pt", GROUPED, 9),
    1210: ("haidass", FLUX / "haidass-lean-reply-20261228/reply.pt", ORIGINAL, 10),
}


LATE_PARENT = FLUX / "h12kv4-lean-32768-20261228/h12kv4.pt"
LATE_PARENT_SHA = "af3c7a73d6e014d871220779a215058b0bbe8c9448de2abee2065231501e470e"
LATE_COMPACT_SHA = "8323cb324db2a786450bc99c76220779035ec36c800ef26cdbd585d5773435d9"
LATE_REPLY_SHA = "432870874f9d7cd56270d8d94bf17250ec7307a658b32418bd5a411e6bd56757"
LATE_REPLIES = {1283: ("full", 9), 1284: ("short", 10)}
UNIFORM_REPLIES = {1289: (16384, 9), 1290: (32768, 10)}
UNIFORM_REPLY_SHA = "42f92d45ed177974433af304bfa6bf570d3f99c9515de841669eed0ad9b22902"
GROUPED_PARENT_SHA = "c24217daecb2afc9b6adfcbeec76fb927af476dd163be29c3eda5fce2909aa9f"


def fd(number):
    return Path(f"/dev/fd/{number}")


def checked(raw, expected):
    if check_output(["zhash", "-"], input=raw).decode().split()[0] != expected:
        raise ValueError(f"Source or receipt digest does not match {expected}")
    return raw


@cache
def sources(late=False):
    path = fd(5)
    expected = (LATE_COMPACT_SHA if late else
                "b6a90c65bcf0eab1e9d03da48d978112b83494533f55f06c273583bbc8d3f2bd")
    raw = checked(path.read_bytes(), expected)
    compact = ModuleType("lean_compact")
    exec(compile(raw, str(path), "exec"), compact.__dict__)
    lean = ModuleType("lean_broad64")
    path = fd(6)
    raw = checked(path.read_bytes(), compact.LEAN_LATE if late else compact.LEAN)
    exec(compile(raw, str(path), "exec"), lean.__dict__)
    scorer = lean.scorer_module(fd(7))
    ref = scorer.pinned_module(fd(8), "recurrent_moe", scorer.MODEL)
    return compact, lean, scorer, ref


@cache
def reference_receipt(wrx, expected):
    path = fd(12) if wrx else ORIGINAL / "result.json"
    reference = path.read_bytes()
    if check_output(["zhash", "-"], input=reference).decode().split()[0] != expected:
        raise ValueError("Wrong original Haidass receipt")
    return json.loads(reference)


@cache
def reply_source(number):
    return fd(number).read_bytes()


def wrx_identity(arm, checkpoint, is_reply, state, compact, lean, scorer, ref, reference):
    parent = WRX / f"{arm}-lean-16384-20261228"
    parent_raw = (parent / "result.json").read_bytes()
    parent_sha = check_output(["zhash", "-"], input=parent_raw).decode().split()[0]
    if parent_sha != WRX_PARENTS[arm]:
        raise ValueError("Wrong WRX 16384 parent receipt")
    _, (cfg,) = lean.pair_layouts(ref, "wrx80", arm, 16384)
    parent_state = dict(step=16384, identity=state["parent_identity"]) if is_reply else state
    identity = lean.continuation_identity(parent_state, cfg, "wrx80", arm, json.loads(parent_raw),
                                          reference["common"])
    if not is_reply:
        return cfg, identity

    trainer = scorer.pinned_module(SimpleNamespace(read_bytes=lambda: reply_source(9)),
                                   "lean_reply", compact.REPLY_TRAINER)
    report = json.loads(checkpoint.with_name("result.json").read_bytes())
    recipe = state["adaptation"]
    expected = dict(stream=trainer.QA2, turns=8261, targets=379141, updates=1033,
                    batch_size=trainer.BATCH, seed=trainer.SEED, peak_lr=trainer.PEAK_LR,
                    warmup=16, schedule="cosine-to-10pct", optimizer="fresh-adamw",
                    betas=[.9, .95], weight_decay=.1, clip=1., balance=.01, context=128,
                    passes=1, labels="answer-and-eos", router_padding=recipe["router_padding"])
    metadata = dict(host="wrx80", arm=arm, parent=str(parent / f"{arm}.pt"),
                    parent_result=parent_sha, parent_step=16384, adaptation=expected)
    optimizer = state["optimizer"]
    slots, groups = optimizer["state"], optimizer["param_groups"]
    if (any(state[key] != value or report[key] != value for key, value in metadata.items())
            or len(report["step_ce_aux_norm"]) != expected["updates"]
            or len(groups) != 1 or not slots or set(groups[0]["params"]) != slots.keys()
            or any(slot["step"].item() != expected["updates"] for slot in slots.values())):
        raise ValueError("Wrong WRX QA2 state, recipe or optimizer")
    return cfg, dict(identity, parent_result=parent_sha, reply_updates=expected["updates"])


def late_identity(job, checkpoint, state, compact, lean, scorer, ref, reference):
    uniform = job in UNIFORM_REPLIES
    if uniform:
        step, reply_fd = UNIFORM_REPLIES[job]
        mode, trainer_sha = "uniform", UNIFORM_REPLY_SHA
    else:
        step = 32768
        if job != 1194:
            mode, reply_fd = LATE_REPLIES[job]
            trainer_sha = LATE_REPLY_SHA
    parent_path, parent_sha = ((LATE_PARENT, LATE_PARENT_SHA) if step == 32768
                               else (GROUPED / "h12kv4.pt", GROUPED_PARENT_SHA))
    checked(parent_path.with_name("result.json").read_bytes(), parent_sha)
    parent = state if job == 1194 else torch.load(
        parent_path, map_location="cpu", weights_only=True, mmap=True)
    args = SimpleNamespace(arm="h12kv4", host="flux", step=step, checkpoint=parent_path,
                           parent=GROUPED / "result.json")
    cfg, identity, _ = compact.endpoint(args, lean, scorer, SimpleNamespace(checked=checked),
                                        ref, parent, reference)
    del parent
    if job == 1194:
        return cfg, dict(identity, parent_result=parent_sha)

    trainer = scorer.pinned_module(SimpleNamespace(read_bytes=lambda: reply_source(reply_fd)),
                                   "lean_reply", trainer_sha)
    recipe = state["adaptation"]
    expected = dict(stream=trainer.QA2, turns=8261, targets=379141, updates=1033,
                    batch_size=trainer.BATCH, seed=trainer.SEED, peak_lr=trainer.PEAK_LR,
                    warmup=16, schedule="cosine-to-10pct", optimizer="fresh-adamw",
                    betas=[.9, .95], weight_decay=.1, clip=1., balance=.01, context=128,
                    passes=1, labels="answer-and-eos", router_padding=recipe["router_padding"])
    if mode == "short":
        expected.update(turns=2596, targets=34204, updates=325, max_reply_including_eos=24)
    if uniform:
        indices = trainer.uniform_indices(8261, 2596)
        expected.update(turns=2596, targets=119714, updates=325,
                        selection="uniform-without-replacement", population=8261,
                        indices_sha256=trainer.digest(",".join(map(str, indices)).encode()),
                        short_overlap=815)
    metadata = dict(host="flux", arm="h12kv4", parent=str(parent_path),
                    parent_result=parent_sha, parent_step=step, adaptation=expected)
    report = json.loads(checkpoint.with_name("result.json").read_bytes())
    optimizer = state["optimizer"]
    slots, groups = optimizer["state"], optimizer["param_groups"]
    if (state["parent_identity"] != identity
            or any(state[key] != value or report[key] != value for key, value in metadata.items())
            or len(report["step_ce_aux_norm"]) != expected["updates"]
            or len(groups) != 1 or not slots or set(groups[0]["params"]) != slots.keys()
            or any(slot["step"].item() != expected["updates"] for slot in slots.values())):
        raise ValueError("Wrong Flux QA2 state, recipe or optimizer")
    return cfg, dict(identity, parent_result=parent_sha, reply_updates=expected["updates"])


def load(job, device="cuda:0", *, uniform_parent=False):
    """Return the native eval model and checkpoint identity; no forward pass."""
    job = int(job)
    if uniform_parent and job != 1181:
        raise ValueError("uniform_parent is only supported for job 1181")
    wrx = job in WRX_JOBS
    late = job == 1194 or job in LATE_REPLIES
    step = 32768 if late else 16384
    uniform = job in UNIFORM_REPLIES
    if uniform:
        arm, is_reply = "h12kv4", True
        step, _ = UNIFORM_REPLIES[job]
        checkpoint = FLUX / f"h12kv4-lean-uniform-{step}-20261228/reply.pt"
    elif late:
        arm = "h12kv4"
        is_reply = job != 1194
        checkpoint = (FLUX / f"h12kv4-lean-{LATE_REPLIES[job][0]}-reply-32768-20261228/reply.pt"
                      if is_reply else LATE_PARENT)
    elif wrx:
        arm, is_reply = WRX_JOBS[job]
        checkpoint = (WRX / f"{arm}-lean-reply-20261228/reply.pt" if is_reply else
                      WRX / f"{arm}-lean-16384-20261228/{arm}.pt")
    else:
        arm, checkpoint, parent, reply_fd = CHECKPOINTS[job]
        is_reply = reply_fd is not None
    compact, lean, scorer, ref = sources(True) if late or uniform or uniform_parent else sources()
    reference = reference_receipt(wrx, lean.CONTINUATION)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if late or uniform:
        cfg, identity = late_identity(job, checkpoint, state, compact, lean, scorer, ref, reference)
    elif wrx:
        cfg, identity = wrx_identity(arm, checkpoint, is_reply, state, compact, lean, scorer, ref,
                                     reference)
    else:
        args = SimpleNamespace(arm=arm, host="flux", step=16384, checkpoint=checkpoint)
        if is_reply:
            args.short_reply = job in SHORT_JOBS.values()
            args.parent = parent / "result.json"
            args.reply_trainer = SimpleNamespace(read_bytes=lambda: reply_source(reply_fd))
            cfg, identity, _ = compact.reply_endpoint(args, lean, scorer, ref, state, reference)
        else:
            if uniform_parent:
                checked(checkpoint.with_name("result.json").read_bytes(), GROUPED_PARENT_SHA)
            cfg, identity, _ = compact.endpoint(args, lean, scorer, None, ref, state, reference)
    with torch.device("cpu"):
        net = scorer.model_for_scoring(ref, cfg, False)
    if not torch.equal(state["model"]["embed.weight"], state["model"]["head.weight"]):
        raise ValueError("Saved embedding and output weights differ")
    net.load_state_dict(state["model"], strict=True, assign=True)
    net.head.weight = net.embed.weight
    if (is_reply or late) and len(state["optimizer"]["state"]) != len(list(net.parameters())):
        raise ValueError("Optimizer does not cover every parameter")
    del state
    net.to(device).eval()
    net.head.weight = net.embed.weight
    return net, dict(identity, job=job, path=str(checkpoint), arm=arm, step=step)
