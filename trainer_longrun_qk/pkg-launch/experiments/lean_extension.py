"""Continue three lean 4096 states on exactly the 96 batches consumed by 1135."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from types import ModuleType

import torch


PAIR = "939ebcd3e0dd68e8e2853a7e33a167744dac138254e9bd523516810a5c1a8bc8"
REFERENCE = "d580cafb1c3ed8a51e7fe8280b7e1e71c002b4f39609c0722314897d845cd071"
PARENTS = {
    ("wrx80", "haidass"): "609a63e49a474d9b7c9c882f09f37adc72dc7062edc019e85448a69a9440bc03",
    ("wrx80", "h12kv4"): "ea62d87fa9570684c3f30cd73ecb1d0d4759258520c06b35393e61e629b6e4c8",
    ("flux", "h12kv4"): "609444171ea7c78aa9b29712f0bafea113e7cf94d1361fd6107f6df4fe3c7920",
}


def boundaries(pair, root, name):
    """Keep 8192 at its own final path and resume the latest completed boundary."""
    save, restore = pair.save, pair.resume_arm
    midpoint = root / (name + "-8192.pt")

    def save_boundary(path, net, opt, step, identity, reports):
        save(midpoint if step == 8192 else path, net, opt, step, identity, reports)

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


def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "pilot", "pair", "reference", "parent", "root", "batches"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=("haidass", "h12kv4"), required=True)
    parser.add_argument("--host", choices=("wrx80", "flux"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    name, root = args.arm, args.root
    source = args.pair.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != PAIR:
        raise ValueError("Wrong 1135 trainer")
    pair = ModuleType("haidass_pair")
    exec(compile(source, "haidass_pair.py", "exec"), pair.__dict__)
    ref = pair.module(args.model, "recurrent_moe", pair.MODEL)
    pilot = pair.module(args.pilot, "recurrent_pilot", pair.PILOT)
    raw = (args.parent / "result.json").read_bytes()
    pilot.check(raw, PARENTS[args.host, name])
    original = json.loads(raw)
    parent = original["common"]
    reference = args.reference.read_bytes()
    pilot.check(reference, REFERENCE)
    target = json.loads(reference)["common"]
    cfg = ref.Config(**original["configs"][name])
    pilot.SEED = parent["seed"]
    if (parent["pkm"] or parent["phrases"] or parent["host"] != args.host
            or original[name][-1]["step"] != 4096 or len(parent["train"]) != 32
            or (cfg.q_heads, cfg.kv_heads) != ((8, 8) if name == "haidass" else (12, 4))
            or parent["train"] != target["train"][:32]
            or any(parent[k] != target[k] for k in ("cursor_after_4096", "held", "optimizer",
                "stream_revision", "model_sha", "pilot_sha", "steps_per_batch", "rows", "micro",
                "train_length", "precision", "balance"))):
        raise ValueError("Not matched to 1135")
    net = ref.RecurrentMoE(cfg, pkm=False)
    common = dict(parent, train=target["train"], cursor_after_16384=target["cursor_after_16384"])
    identity = dict(common, config=asdict(cfg))
    boundaries(pair, root, name)
    if args.preflight:
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, betas=(.9, .95), weight_decay=.1, fused=True)
        pair.resume_arm(root / (name + ".pt"), net, opt, identity, False, args.parent / (name + ".pt"))
        return
    if (root.resolve() == args.parent.resolve() or (root / "result.json").exists()
            or (root.exists() and not args.resume and any(root.iterdir()))):
        raise FileExistsError(root)
    if str(torch.__version__) != parent["torch"] or torch.cuda.get_device_name() != parent["device"]:
        raise ValueError("Unexpected execution environment")
    train, held, hashes, cursor = pair.stream(args.batches.read_bytes(), pilot, parent)
    if hashes != common["train"] or cursor != common["cursor_after_16384"]:
        raise ValueError("Expected exact 1135 batches 33–128 and endpoint cursor")
    print(name, "1135 batch pins, held and cursor matched", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    reports = pair.arm(root, name, net, pilot, train, held.cuda(), identity, args.resume, args.parent)
    if reports is not None:
        result = dict(common=common, configs={name: asdict(cfg)}, parent_result=PARENTS[args.host, name],
                      reference_result=REFERENCE)
        result[name] = reports
        with (root / "result.json").open("x") as f:
            json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
