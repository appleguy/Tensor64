"""Resume matched lean checkpoints without resetting the stream."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from types import ModuleType

import torch


PAIR = "645a5bf178436f08970294bec10372b09aff9fe9229d7c40265824395e763974"
LATE_BATCHES = "26127049508dbb6379b119f56eafb68e7b1e2bdbd66a705c26e5759587b793e9"
REFERENCE = "d580cafb1c3ed8a51e7fe8280b7e1e71c002b4f39609c0722314897d845cd071"
ON_24576 = "f0832f902220eb21433d7c384e6a80009b24709f5e22bc74eb9f1ea758c6414b"
PARENTS = {
    ("wrx80", "haidass"): "609a63e49a474d9b7c9c882f09f37adc72dc7062edc019e85448a69a9440bc03",
    ("wrx80", "h12kv4"): "ea62d87fa9570684c3f30cd73ecb1d0d4759258520c06b35393e61e629b6e4c8",
    ("flux", "h12kv4"): "609444171ea7c78aa9b29712f0bafea113e7cf94d1361fd6107f6df4fe3c7920",
}


def boundaries(pair, root, name, middle):
    """Keep the intermediate save and resume the latest completed boundary."""
    save, restore = pair.save, pair.resume_arm
    midpoint = root / f"{name}-{middle}.pt"

    def save_boundary(path, net, opt, step, identity, reports):
        save(midpoint if step == middle else path, net, opt, step, identity, reports)

    def resume_boundary(path, net, opt, identity, resume, parent_path):
        if resume and not path.exists() and midpoint.exists():
            path = midpoint
        step, reports = restore(path, net, opt, identity, resume, parent_path)
        if (len(opt.state) != len(list(net.parameters())) or not opt.state
                or any(int(state["step"]) != step for state in opt.state.values())):
            raise ValueError("Incomplete optimizer recovery")
        print(name, "restored", step, len(opt.state), "AdamW counters", flush=True)
        return step, reports

    pair.save, pair.resume_arm = save_boundary, resume_boundary


def cooldown(pilot, model, optimizer, batch, step):
    """Same four-row pilot update, with a linear cooldown from step 16384."""
    if not 16384 < step <= 32768 or any(t.shape[0] != 4 for t in batch):
        raise ValueError("Expected four fresh rows in the second interval")
    for group in optimizer.param_groups:
        group["lr"] = .0008 * (32768-step) / 16384
    optimizer.zero_grad(set_to_none=True)
    terms = []
    for part in zip(*(column.split(2) for column in batch), strict=True):
        ce, aux = pilot.loss(model, part)
        ((ce + .01 * aux) / 2).backward()
        terms.append(torch.stack((ce.detach(), aux.detach())))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return torch.cat((torch.stack(terms).mean(0), norm.reshape(1)))


def install_cooldown(pair, pilot):
    """The source checkpoint predates the schedule. Resumes must match it."""
    resume = pair.resume_arm

    def restore(path, model, optimizer, target, continuing, parent_path):
        if not continuing:
            target = dict(target)
            target.pop("cooldown")
        return resume(path, model, optimizer, target, continuing, parent_path)

    pair.resume_arm = restore
    pilot.update = lambda *args: cooldown(pilot, *args)


def retain_body(source, state, model, opt):
    """Keep AdamW slots by parameter name when removing the product-key layer."""
    saved = state["optimizer"]
    group, = saved["param_groups"]
    # The pinned parent created AdamW with net.parameters() after tying its head.
    ids = dict(zip((k for k, _ in source.named_parameters()), group["params"], strict=True))
    body = dict(model.named_parameters())
    if (set(body) != {k for k in ids if not k.startswith("pkm.")}
            or len(ids) <= len(body) or set(ids.values()) != set(saved["state"])):
        raise ValueError("Unexpected memory parent parameter mapping")
    model.load_state_dict({k: v for k, v in state["model"].items()
                           if not k.startswith("pkm.")}, strict=True)
    keep = [ids[k] for k in body]
    slots = {i: saved["state"][i] for i in keep}
    for p, slot in zip(body.values(), slots.values(), strict=True):
        if any(slot[k].shape != p.shape for k in ("exp_avg", "exp_avg_sq")):
            raise ValueError("Wrong AdamW body slot shape")
    opt.load_state_dict(dict(state=slots, param_groups=[dict(group, params=keep)]))


def install_early_only(pair, ref, parent, checkpoint=None):
    resume = pair.resume_arm
    cutoff = 24576 if checkpoint is not None else 16384

    def restore(path, model, opt, target, continuing, parent_path):
        if continuing and path.exists():
            return resume(path, model, opt, target, True, parent_path)
        if checkpoint is not None:
            if subprocess.check_output(["zhash", str(checkpoint)]).decode().split()[0] != ON_24576:
                raise ValueError("Wrong 1277 midpoint file")
        state = torch.load(checkpoint or parent_path.with_name("on.pt"), map_location="cpu",
                           weights_only=True, mmap=True)
        last = state["reports"][-1]
        if (state["identity"] != dict(parent, pkm=True) or state["step"] != cutoff
                or last["step"] != cutoff or last["arm"] != "on"):
            raise ValueError(f"Wrong {cutoff} memory-on parent")
        if checkpoint is not None and [g["lr"] for g in state["optimizer"]["param_groups"]] != [.0004]:
            raise ValueError("Wrong midpoint cooldown rate")
        with torch.device("meta"):
            source = ref.RecurrentMoE(ref.Config.haidass(), pkm=True)
        retain_body(source, state, model, opt)
        torch.set_rng_state(state["cpu_rng"])
        if model.embed.weight.is_cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        return state["step"], state["reports"]

    pair.resume_arm = restore


def memory_arm(args, pair, ref, pilot, original):
    """Continue one original 1135 arm from its own optimizer, never a layout surrogate."""
    drop = args.early_only or args.drop_at_24576 is not None
    name = "off" if drop else args.arm
    root = args.root
    parent = original["common"]
    net = ref.RecurrentMoE(ref.Config.haidass(), pkm=name == "on")
    train, held, hashes, cursor = pair.stream(args.batches.read_bytes(), pilot, parent, until=32768)
    pilot.check("".join(hashes[128:]).encode(), LATE_BATCHES)
    common = dict(parent, train=hashes, cursor_after_32768=cursor)
    if args.cool:
        common["cooldown"] = dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear")
    if args.early_only:
        common["pkm_until"] = 16384
        install_early_only(pair, ref, parent)
    elif args.drop_at_24576 is not None:
        # The saved on checkpoint already binds all 256 batches and the cooldown.
        install_early_only(pair, ref, dict(common), args.drop_at_24576)
        common.update(pkm_until=24576, pkm_parent_zhash=ON_24576)
    identity = dict(common, pkm=name == "on")
    pilot.SEED = parent["seed"]
    boundaries(pair, root, name, 24576)
    if args.cool:
        install_cooldown(pair, pilot)
    if args.preflight:
        opt = torch.optim.AdamW(net.parameters(), lr=.0008, fused=True)
        src = args.parent / (args.arm + ".pt")
        if drop:
            start, _ = pair.resume_arm(root / "off.pt", net, opt, identity, False, src)
            first, reads = pair.window(identity)
            index, offset = divmod(start - first, 128)
            if offset or start + 128 * (len(train) - index) != reads[-1]:
                raise ValueError("Incomplete continuation window")
            for i in (index, len(train) - 1):
                pilot.check(train[i].numpy().tobytes(), hashes[first // 128 + i])
            print("Matched batches", start // 128 + 1, "through", reads[-1] // 128)
        else:
            state = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
            if state["step"] != 16384 or state["identity"] != dict(parent, pkm=name == "on"):
                raise ValueError("Wrong 1135 arm")
            net.load_state_dict(state["model"], strict=True)
            opt.load_state_dict(state["optimizer"])
            assert len(opt.state) == len(list(net.parameters()))
            assert all(int(v["step"]) == 16384 for v in opt.state.values())
        print(name, len(hashes), cursor, len(opt.state), "optimizer slots")
        return
    if (root / "result.json").exists() or (root.exists() and not args.resume and any(root.iterdir())):
        raise FileExistsError(root)
    if str(torch.__version__) != parent["torch"] or torch.cuda.get_device_name() != parent["device"]:
        raise ValueError("Unexpected execution environment")
    root.mkdir(parents=True, exist_ok=True)
    reports = pair.arm(root, name, net, pilot, train, held.cuda(), identity, args.resume, args.parent)
    if reports is not None:
        with (root / "result.json").open("x") as out:
            json.dump(dict(common=common, parent_result=REFERENCE, **{name: reports}), out, allow_nan=False)


def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "pilot", "pair", "reference", "parent", "root", "batches"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=("haidass", "h12kv4", "on", "off"), required=True)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--cool", action="store_true")
    schedule.add_argument("--steady", action="store_true", help="Keep the original 1135 pilot rate")
    removal = parser.add_mutually_exclusive_group()
    removal.add_argument("--early-only", action="store_true",
                         help="Start from 1135 on and remove memory at step 16384")
    removal.add_argument("--drop-at-24576", type=Path, help="Remove memory from the 1277 midpoint")
    parser.add_argument("--host", choices=("wrx80", "flux"), required=True)
    parser.add_argument("--until", type=int, choices=(16384, 32768), default=16384)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    name, root = args.arm, args.root
    if args.steady and (name not in ("on", "off") or args.early_only):
        parser.error("--steady requires an unmodified 1135 on or off parent")
    if args.early_only and name != "on":
        parser.error("--early-only requires --arm on")
    if args.drop_at_24576 and not (name == "on" and args.cool):
        parser.error("--drop-at-24576 requires --arm on --cool")
    late = args.until == 32768
    first = 16384 if late else 4096
    source = args.pair.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != PAIR:
        raise ValueError("Wrong 1135 trainer")
    pair = ModuleType("haidass_pair")
    exec(compile(source, "haidass_pair.py", "exec"), pair.__dict__)
    ref = pair.module(args.model, "recurrent_moe", pair.MODEL)
    pilot = pair.module(args.pilot, "recurrent_pilot", pair.PILOT)
    raw = (args.parent / "result.json").read_bytes()
    original = json.loads(raw)
    if name in ("on", "off"):
        if not ((args.cool or args.steady) and late and args.host == "flux"):
            parser.error("Select --cool or --steady for the original Flux pair through 32768")
        pilot.check(raw, REFERENCE)
        pilot.check(args.reference.read_bytes(), REFERENCE)
        return memory_arm(args, pair, ref, pilot, original)
    if args.cool and not (late and args.host == "flux" and name == "h12kv4"):
        parser.error("Lean cooldown requires the Flux 12/4 parent at 16384")
    initial = PARENTS[args.host, name]
    if late:
        if original["parent_result"] != initial or original["reference_result"] != REFERENCE:
            raise ValueError("Wrong 16384 parent lineage")
    else:
        pilot.check(raw, initial)
    parent = original["common"]
    reference = args.reference.read_bytes()
    pilot.check(reference, REFERENCE)
    target = json.loads(reference)["common"]
    cfg = ref.Config(**original["configs"][name])
    pilot.SEED = parent["seed"]
    if (parent["pkm"] or parent["phrases"] or parent["host"] != args.host
            or original[name][-1]["step"] != first or len(parent["train"]) != first // 128
            or parent["seed"] != (181219 if args.host == "wrx80" else 181218)
            or (cfg.q_heads, cfg.kv_heads) != ((8, 8) if name == "haidass" else (12, 4))
            or parent["train"] != target["train"][:first // 128]
            or (late and parent["cursor_after_16384"] != target["cursor_after_16384"])
            or any(parent[k] != target[k] for k in ("cursor_after_4096", "held", "optimizer",
                "stream_revision", "model_sha", "pilot_sha", "steps_per_batch", "rows", "micro",
                "train_length", "precision", "balance"))):
        raise ValueError("Not matched to 1135")
    net = ref.RecurrentMoE(cfg, pkm=False)
    if not args.preflight or late:
        train, held, hashes, cursor = pair.stream(args.batches.read_bytes(), pilot, parent, until=args.until)
        if late:
            pilot.check("".join(hashes[128:]).encode(), LATE_BATCHES)
        elif hashes != target["train"] or cursor != target["cursor_after_16384"]:
            raise ValueError("Expected exact 1135 batches 33–128 and endpoint cursor")
    else:
        hashes, cursor = target["train"], target["cursor_after_16384"]
    common = dict(parent, train=hashes, **{f"cursor_after_{args.until}": cursor})
    if args.cool:
        pilot.check(raw, "c24217daecb2afc9b6adfcbeec76fb927af476dd163be29c3eda5fce2909aa9f")
        common["cooldown"] = dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear")
    identity = dict(common, config=asdict(cfg))
    boundaries(pair, root, name, pair.window(identity)[1][0])
    if args.cool:
        install_cooldown(pair, pilot)
    if args.preflight:
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, betas=(.9, .95), weight_decay=.1, fused=True)
        pair.resume_arm(root / (name + ".pt"), net, opt, identity, False, args.parent / (name + ".pt"))
        return
    if (root.resolve() == args.parent.resolve() or (root / "result.json").exists()
            or (root.exists() and not args.resume and any(root.iterdir()))):
        raise FileExistsError(root)
    if str(torch.__version__) != parent["torch"] or torch.cuda.get_device_name() != parent["device"]:
        raise ValueError("Unexpected execution environment")
    print(name, len(hashes), "batch pins, held and cursor matched", cursor, flush=True)
    root.mkdir(parents=True, exist_ok=True)
    reports = pair.arm(root, name, net, pilot, train, held.cuda(), identity, args.resume, args.parent)
    if reports is not None:
        result = dict(common=common, configs={name: asdict(cfg)}, parent_result=pair.digest(raw),
                      reference_result=REFERENCE)
        result[name] = reports
        with (root / "result.json").open("x") as f:
            json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
