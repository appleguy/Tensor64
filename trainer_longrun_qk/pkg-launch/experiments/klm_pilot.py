"""KLM-1.6 Base, same-map teacher for the first 256 matched S1 updates."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType

import torch

from n1data.matched import MatchedRows, PACKING, VOCABS, vocabulary
from n1stack.manifest import file_sha256
from training.identity import atomic_json, check_arm, check_data
from training.kd_cache import write_cache
from training.kd_identity import VERSION, canonical_config_sha256
from training.kd_packing import PACKER_POLICY

REVISION = "9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6"
PINS = {
    "config.json": "b656237949276aa56ff7ad6a8902e4037175e52740704d4b02ee839204aa229e",
    "configuration_klm.py": "7171309c1a10739e08b7e3ef525300a49691a73b19057fefce4ae69c54e07825",
    "modeling_klm.py": "12bd82d1e41bb3d1872b84aa48461c6a0ebc874a9f398834d28fced2997b9804",
    "model.safetensors": "a30da057d1eae14194260474215630686f50e63b714b68833854bd6a46edf4be",
    "tokenizer.json": VOCABS["klm4k"].sha256,
}
STEPS, GLOBAL_ROWS, TOPK = 256, 64, 32
TEACHER = "MinimaLabs/KLM-1.6"
CHECKPOINT = PINS["model.safetensors"]
WEIGHT = 0.3


def snapshot_file(name):
    """Load the published bytes directly from the existing snapshot, without a disk cache."""
    root = f"/mnt/d/t64/hf/hub/models--MinimaLabs--KLM-1.6/snapshots/{REVISION}"
    raw = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                                   "flux", "cat", f"{root}/{name}"])
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != PINS[name]:
        raise ValueError(f"KLM snapshot differs for {name}")
    return raw


def load_teacher(device):
    from distillkit import signals
    from safetensors.torch import load

    if file_sha256(Path(signals.__file__)) != "c1ed0e54478e4a45f68baf240decfb73026fdbd4ef0cef6e9ea48c74b6855306":
        raise ValueError("Expected DistillKit signals from 59573b8b")
    snapshot_file("tokenizer.json")
    cfg = json.loads(snapshot_file("config.json"))
    if [cfg[k] for k in ("pad_token_id", "bos_token_id", "eos_token_id", "vocab_size")] != [0, 1, 2, 4160]:
        raise ValueError("Wrong KLM token or output layout")
    # The publisher's two pinned source modules use a relative import.
    package = "_matched_klm"
    sys.modules[package] = ModuleType(package)
    for leaf in ("configuration_klm", "modeling_klm"):
        module = ModuleType(f"{package}.{leaf}")
        module.__package__ = package
        module.__file__ = f"{leaf}.py"
        sys.modules[module.__name__] = module
        exec(compile(snapshot_file(module.__file__), module.__file__, "exec"), module.__dict__)
    teacher = module.KLMForCausalLM(module.KLMConfig.from_dict(cfg))
    raw = snapshot_file("model.safetensors")
    teacher.load_state_dict(load(raw), strict=True)
    source = signals.OnlineSignalSource(teacher.eval().to(device), VOCABS["klm4k"].size,
                                        teacher_kwargs={"use_cache": False})
    return source, raw


def predictions(source, device):
    """The release resets its attention, n-gram state, convolutions and recurrence after EOS 2."""
    def logits(x, segment, position):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            # No injected BOS or attention_mask. Right padding cannot affect earlier positions.
            out = source.get_signal({"input_ids": x.to(device)}).logits.float()
            out[..., :2] = torch.finfo(torch.float32).min
            return out
    return logits


def write_recipe(root, control, digest):
    """Generate an independent arm from the exact CE identity. No parent weights are read."""
    v = VOCABS["klm4k"]
    objective = dict(version=VERSION, cache_manifest_sha256=digest, teacher_sha256=CHECKPOINT,
                     context_policy=PACKER_POLICY, packing=PACKING, overlap_prefix=0, carry=0,
                     clamp=float(control["resolved"]["env"]["T64_ROUTE_CLAMP"]),
                     weight=WEIGHT, temperature=1., renorm_topk=False)
    config = dict(**objective, vocab=v.size, tokenizer_sha256=v.sha256, cache_dir=str(root / "cache"))
    kd = dict(path=str(root / "kd.json"),
              config_sha256=canonical_config_sha256(**objective, topk=TOPK))
    recipe = dict(env={}, parent_step=None, looks=[STEPS], stop=STEPS, kd=kd,
                  checkpoint_every=control["resolved"]["execution"]["checkpoint_every"],
                  role="treatment", control_arm_id=control["run_id"], comparison="s1.klm4k.kd256")
    atomic_json(root / "kd.json", config)
    atomic_json(root / "next.json", recipe)


def capture(arm, root):
    control = check_arm(arm)
    recipe = control["resolved"]
    v = vocabulary(recipe)
    if (v != VOCABS["klm4k"] or recipe["variant"] != "ce" or recipe["looks"][0] != STEPS
            or recipe.get("lineage") or recipe["data"].get("prefix") or recipe["data"]["carry"]
            or recipe["data"].get("join_contiguous")):
        raise ValueError("Expected a fresh KLM CE control with a save at 256")
    if any((root / name).exists() for name in ("cache", "kd.json", "next.json")):
        raise FileExistsError("Pilot already present. Reuse the existing targets.")
    folder = Path(recipe["data"]["path"])
    facts = check_data(folder, recipe)
    count = STEPS * GLOBAL_ROWS
    rows = MatchedRows(folder, "klm4k", facts["rows"])[:count]
    if rows.shape != (count, 5, 512):
        raise ValueError("Pilot needs exactly the first 16,384 rows")
    start = time.monotonic()
    source, raw = load_teacher("cuda")
    teacher = dict(model_id=TEACHER, revision=REVISION, sha256=CHECKPOINT, precision="bf16-autocast",
                   capture="DistillKit OnlineSignalSource 59573b8b", exclude_ids=[0, 1],
                   start_row=0, end_row=count)
    digest = write_cache(root / "cache", rows=rows, logits_fn=predictions(source, "cuda"),
                         k=TOPK, teacher=teacher, tokenizer_sha256=v.sha256, vocab=v.size,
                         teacher_checkpoint=raw, packing_contract=PACKING, global_rows=GLOBAL_ROWS,
                         data_manifest_sha256=recipe["data_sha"], data_train_sha256=facts["train_sha"],
                         batch=128, shard_rows=2048)
    write_recipe(root, control, digest)
    manifest = json.loads((root / "cache/cache-manifest.json").read_bytes())
    print(json.dumps(dict(cache_manifest_sha256=digest, teacher=teacher, control=control["run_id"],
                          seconds=time.monotonic() - start, stats=manifest["stats"],
                          targets=manifest["packing"]["counts"], convention=manifest["convention_probe"],
                          peak_bytes=torch.cuda.max_memory_allocated(),
                          bytes=sum(f.stat().st_size for f in (root / "cache").iterdir()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", type=Path, required=True, help="The clean KLM CE arm")
    parser.add_argument("--root", type=Path, required=True, help="Separate KD pilot root")
    args = parser.parse_args()
    capture(args.arm, args.root.resolve())


if __name__ == "__main__":
    main()
