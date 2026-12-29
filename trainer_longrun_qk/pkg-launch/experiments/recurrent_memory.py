"""Matched 1191 body continuations with 24 expert visits and optional shared PKM."""
import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import torch


PAIR = "939ebcd3e0dd68e8e2853a7e33a167744dac138254e9bd523516810a5c1a8bc8"
FAST_PAIR = "1035ee2845b69996d5d35c6e4bcf9346c6d8c7a1a8fa433a8b6cc4561f412a9d"
MODEL = "18c29d356355a3d60c9afd8c9910949156291d2e5ac29874d7d82f9b084f0ec3"
REPLY = "8e4d37cac22c5b429781b2ec0f49b9955b1a04a51a6de44e3c9d05a6f366800d"
PARENT = "bf57594551693871b0e05db43aed2607423bd0f82298cb0597b57e7a4e4432d5"
STREAM = "f40a75b61e49c8a4ffd4ab6ac91e47151ac02f31c5029913d37715dc5e42dbc9"


def modules(args):
    raw = args.pair.read_bytes()
    pair_sha = subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]
    if pair_sha not in (PAIR, FAST_PAIR) or (args.fast_values and pair_sha != FAST_PAIR):
        raise ValueError("Wrong pair trainer")
    pair = ModuleType("haidass_pair")
    sys.modules[pair.__name__] = pair
    exec(compile(raw, "haidass_pair.py", "exec"), pair.__dict__)
    pilot = pair.module(args.pilot, "recurrent_pilot", pair.PILOT)
    ref = pair.module(args.model, "recurrent_moe", MODEL)
    reply = pair.module(args.reply, "lean_reply", REPLY)
    return pair, pilot, ref, reply, pair_sha


def inputs(raw, base, pilot, pair):
    pilot.check(raw, STREAM)
    size = 3 * 128 * 2048 * 4
    end = 32 * size
    tail = end + size // 4
    cursors = json.loads(raw[tail:])
    if cursors["start"] != base["cursor_after_32768"] or any(
            cursors["end"][d][0] <= cursors["start"][d][0] for d in pilot.DOMAINS):
        raise ValueError("Wrong continuation cursor")
    pilot.check(raw[end:tail], pilot.HELD)
    hashes = [pair.digest(raw[i:i + size]) for i in range(0, end, size)]
    if len(set(hashes) - set(base["train"])) != 32:
        raise ValueError("Repeated training batch")
    train = torch.frombuffer(raw, dtype=torch.int32, count=end // 4).view(32, 3, 128, 2048)
    held = torch.frombuffer(raw, dtype=torch.int32, count=(tail-end) // 4, offset=end).view(3, 32, 2048)
    return train, held, hashes, cursors


def initialize(path, base, cfg, ref, enabled):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if ck["step"] != 32768 or ck["identity"] != dict(base["common"], config=base["configs"]["h12kv4"]):
        raise ValueError("Need the 1191 h12kv4 endpoint")
    if not torch.equal(ck["model"]["embed.weight"], ck["model"]["head.weight"]):
        raise ValueError("Parent head is not tied")
    net = ref.RecurrentMoE(cfg, pkm=enabled)
    missing, extra = net.load_state_dict(ck["model"], strict=False)
    expected = {"pkm." + name for name in net.pkm.state_dict()} if enabled else set()
    if set(missing) != expected or extra:
        raise ValueError((missing, extra))
    return net


@torch.no_grad()
def panels(pilot, net, held, top, *, reply, widths):
    # The stock trainer's uniform fanout check does not apply to 2/2/4/4.
    bank = net.pkm
    rows = []
    hook = None
    if bank is not None:
        hook = bank.values.register_forward_pre_hook(
            lambda _, args: rows.append(args[0].detach().flatten()))
    try:
        record = reply.evaluate_profile(pilot, net, held, widths)
    finally:
        if hook is not None:
            hook.remove()
    if bank is not None:
        hits = torch.bincount(torch.cat(rows), minlength=bank.values.num_embeddings)
        sites = tuple(site for site in ("early", "late") if site in net.pkm_sites)
        picks_per_site = record["targets"] * bank.heads * bank.picks
        picks = picks_per_site * len(sites)
        if hits.sum().item() != picks:
            raise ValueError("Missing bank reads")
        record["pkm"] = dict(picks=picks, unique=hits.count_nonzero().item(),
                             rows=hits.numel(), max_hits=hits.max().item())
        if len(sites) == 2:
            if (bank.heads, bank.picks) != (4, 4):
                raise ValueError("Expected four heads and four picks at each site")
            per_site = {}
            for index, site in enumerate(sites):
                site_hits = torch.bincount(torch.cat(rows[index::len(sites)]), minlength=hits.numel())
                if site_hits.sum().item() != picks_per_site:
                    raise ValueError(f"Wrong bank reads at {site}")
                per_site[site] = dict(picks=picks_per_site, unique=site_hits.count_nonzero().item(),
                                      max_hits=site_hits.max().item())
            record["pkm"]["per_site"] = per_site
        try:
            net.pkm = None
            record["bypass"] = reply.evaluate_profile(pilot, net, held, widths)
        finally:
            net.pkm = bank
    return {"128": record}


def check_zero_start(net, sample, pilot):
    """Values learn first. The query and keys can receive gradients once values differ."""
    x, _, reset = sample
    with torch.no_grad():
        if not torch.equal(net(x, reset)[0], net(x, reset, pkm=False)[0]):
            raise ValueError("Zero values changed initial logits")
    ce, aux = pilot.loss(net, sample)
    (ce + .01 * aux).backward()
    table = net.pkm.values.weight
    norm = table.grad.norm()
    if not torch.isfinite(norm) or norm <= 0 or any(
            p.grad.count_nonzero() for p in (net.pkm.keys, net.pkm.query.weight)):
        raise ValueError("Wrong gradient path at zero initialization")
    # Test a local perturbation on CPU only. No optimizer or checkpoint is created.
    with torch.no_grad():
        table.add_(table.grad, alpha=-.01)
    net.zero_grad(set_to_none=True)
    print("Initial logits equal bypass, value gradient norm", norm.item(), "initial CE", ce.item())


def main():
    parser = argparse.ArgumentParser()
    for key in ("pair", "model", "pilot", "reply", "batches", "parent", "root"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=("on", "off"), required=True)
    parser.add_argument("--placement", choices=("early", "late", "early+late"), default="early")
    parser.add_argument("--zero-values", action="store_true")
    parser.add_argument("--fast-values", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.arm == "off" and args.placement != "early":
        parser.error("The existing off control is shared across placements")
    if args.zero_values and (args.arm != "on" or args.placement != "early"):
        parser.error("The zero-value comparison uses one early read")
    if args.fast_values and (args.arm != "on" or args.placement != "late"):
        parser.error("The faster value comparison uses one late read")
    pair, pilot, ref, reply, pair_sha = modules(args)
    raw = args.parent.with_name("result.json").read_bytes()
    pilot.check(raw, PARENT)
    base = json.loads(raw)
    train, held, hashes, cursors = inputs(bytearray(args.batches.read_bytes()), base["common"], pilot, pair)
    pilot.SEED = base["common"]["seed"]
    torch.manual_seed(pilot.SEED)
    config = dict(base["configs"]["h12kv4"], pkm_placement=args.placement)
    if args.placement == "early+late":
        config.update(pkm_heads=4, picks=4)
    cfg = ref.Config(**config)
    net = initialize(args.parent, base, cfg, ref, args.arm == "on")
    widths = reply.install_profile(net, "late4")
    pair.panels = partial(panels, reply=reply, widths=widths)
    common = dict(parent_job=1191, parent_step=32768, parent_result=PARENT, seed=pilot.SEED,
                  train=hashes, stream=STREAM, held=pilot.HELD, cursor_after_32768=cursors["start"],
                  cursor_after_36864=cursors["end"], config=asdict(cfg), pkm=net.pkm is not None,
                  profile="late4", layer_fanout=widths, model_sha=MODEL, pair_sha=pair_sha,
                  pilot_sha=pair.PILOT, reply_sha=REPLY, steps_per_batch=128, train_length=512,
                  rows=4, micro=2, phrases=False, balance=.01, torch=str(torch.__version__),
                  precision="BF16 autocast", optimizer="fresh AdamW .9/.95 wd .1 clip 1 warm16 to .0008")
    if args.fast_values:
        common["value_lr_scale"] = 4
    if args.zero_values:
        torch.nn.init.zeros_(net.pkm.values.weight)
        common["value_init"] = "zero"
    if args.preflight:
        sample = tuple(t[:1, :16] for t in pilot.windows(train[0], 512))
        if args.zero_values:
            check_zero_start(net, sample, pilot)
        if args.fast_values:
            opt = pair.make_optimizer(net, common["value_lr_scale"])
            body, values = opt.param_groups
            if (values["params"][0] is not net.pkm.values.weight
                    or len(values["params"]) != 1 or values["weight_decay"] != .025):
                raise ValueError("Wrong memory value group")
            del opt, body, values
        ce, aux = pilot.loss(net, sample)
        (ce + .01 * aux).backward()
        if not torch.isfinite(ce + aux) or (net.pkm is not None and not all(
                torch.isfinite(g.norm()) and g.norm() > 0 for g in
                (net.pkm.keys.grad, net.pkm.values.weight.grad, net.pkm.query.weight.grad))):
            raise ValueError("Invalid CPU loss or memory gradient")
        net.zero_grad(set_to_none=True)
        if args.zero_values:
            torch.nn.init.zeros_(net.pkm.values.weight)
        sample_held = held[:, :, :128].contiguous()
        report = pair.panels(pilot, net, sample_held, cfg.top)["128"]
        print(args.arm, cfg.pkm_placement, "parent 1191", pilot.SEED, widths, hashes[0], hashes[-1],
              "probe CE", ce.item(), "parameters", sum(p.numel() for p in net.parameters()),
              "held sample targets", report["targets"], "CE", report["ce"],
              "bypass", report.get("bypass", {}).get("ce"),
              "reads", report.get("pkm"))
        return
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists() or (not args.resume and any(
            (root / name).exists() for name in ("metrics.jsonl", "on.pt", "off.pt"))):
        raise FileExistsError(root)
    if args.resume and not (root / (args.arm + ".pt")).is_file():
        raise FileNotFoundError("Missing local checkpoint")
    common["device"] = torch.cuda.get_device_name()
    print("Starting", args.arm, cfg.pkm_placement, common["device"], widths, hashes[0], flush=True)
    reports = pair.arm(root, args.arm, net, pilot, train, held.cuda(), common, args.resume)
    if reports is None:
        return 75
    with (root / "result.json").open("x") as out:
        json.dump({"common": common, args.arm: reports}, out, allow_nan=False)


if __name__ == "__main__":
    sys.exit(main())
