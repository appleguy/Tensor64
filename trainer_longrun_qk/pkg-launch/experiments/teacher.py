"""Prepare matched N1 targets once on the designated Flux scoring device.

Only the profile wrapper submits jobs. Refuse other hardware, an existing
destination, unverified code or an unpinned teacher. Save no text or raw logits.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import tomllib

import numpy as np

from experiments.compass import (_array, _json, _locations, _matches, _training,
                                 recipe, require, TEACHER, TEACHER_MODEL)
from n1data import corpus as data
from n1stack.release import no_links, read_file
from training.identity import atomic_json, sha256_file

MODEL = TEACHER_MODEL
PROGRESS = [2178752, 854016, 1115521024, 1114862799]
SHARD_ROWS = 8192
MIN_FREE = 24 * 1024**3


def preflight(profile, plan, library, env):
    score = profile["slurm"]["partitions"]["score"]
    node = env.get("SLURMD_NODENAME", socket.gethostname()).split(".")[0]
    require(node == score["node"] == "flux" and env.get("SLURM_JOB_ID","").isdigit()
            and env.get("SLURM_JOB_PARTITION") == "score",
            "teacher must run inside a Flux score allocation")
    require(score["gpu_pin_uuid"].startswith("GPU-") and
            env.get("CUDA_VISIBLE_DEVICES") == score["gpu_pin_uuid"],
            "wrong or ambiguous teacher device")
    settings = profile["teacher"]
    _matches(settings, dict(library=str(library), model_py_sha256=MODEL,
              checkpoint=plan["teacher"]["checkpoint"], checkpoint_sha256=TEACHER),
             "teacher deployment")
    weights = Path(settings["checkpoint"])
    no_links(weights)
    no_links(library/"model.py")
    require(library.is_absolute() and library.resolve() == library and library.name == "l1",
            "invalid library directory")
    require(sha256_file(library/"model.py") == MODEL and sha256_file(weights) == TEACHER,
            "teacher source or checkpoint digest differs")
    return weights


def frozen(library, weights, device):
    import torch
    for key in tuple(os.environ):
        if key.startswith("T64_"):
            del os.environ[key]
    os.environ.update(T64_CONTEXT="512",T64_FUSED_ATTN="0")
    # Only this standalone model file is used by the torch backend. Never
    # import the archived trainer or run its launcher or package initializer.
    spec = importlib.util.spec_from_file_location("n1_frozen_teacher", library/"model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    require((module.CONTEXT,module.WIDTH,module.HEAD,module.EXPERTS)==(512,512,64,29),
            "teacher architecture mismatch")
    state = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
    require([int(x) for x in state["progress"]] == PROGRESS, "teacher progress differs")
    identity = state["identity"]
    _matches(identity, dict(ctx=512,gqa=True,grouped=True,passes=3,reads=21,
             slots=18,refinement=128,salts=list(module.HASH_SALTS)), "teacher identity")
    net = module.R1(gqa=True,grouped=True,backend="torch")
    net.load_state_dict(state["model"], strict=True)
    require(tuple(net.embedding.weight.shape)==(2048,512), "teacher vocabulary differs")
    return net.eval().requires_grad_(False).to(device)


def space_required(rows):
    # int16 indices, float32 probabilities and tail, uint8 loss mask and
    # 32-byte row digest, plus space for headers and operational headroom.
    return rows * (512*(64*6+4+1)+32) + MIN_FREE


def check_samples(cache, manifest, samples):
    """Compare saved sparse targets to an independent CPU softmax on the original logits."""
    require(len({(r,c) for r,c,_ in samples}) >= 3, "insufficient direct teacher samples")
    max_error = 0.
    for row, column, logits in samples:
        group = next(s for s in manifest["shards"]
                     if s["first_row"] <= row < s["first_row"]+s["rows"])
        def at(key):
            array = np.load(cache/group["files"][key]["file"],mmap_mode="r",allow_pickle=False)
            return np.array(array[row-group["first_row"],column])
        ids = at("topk_idx").astype(np.int64)
        require(len(np.unique(ids)) == 64 and ids.min()>=0 and ids.max()<2048 and
                at("teacher_mask").item()==1, "invalid teacher sample")
        p = np.exp(logits.astype(np.float64)-float(logits.max()))
        p /= p.sum()
        rest = np.ones(2048, dtype=bool)
        rest[ids] = False
        require(p[ids].min() >= p[rest].max(), "sample is not a top-64 partition")
        error = max(float(np.abs(at("topk_prob")-p[ids]).max()),
                    abs(float(at("tail_prob"))-float(p[rest].sum())))
        require(error <= 2.e-6, "sampled cache probabilities differ from direct teacher")
        max_error = max(max_error,error)
    return {"positions":len(samples),"max_abs_error":max_error}


def run(root, corpus, cache, library, batch):
    plan = recipe(root)
    profile = tomllib.loads(read_file(root.parent/"config/machine.toml").decode())
    weights = preflight(profile,plan,library,os.environ)
    _locations(root, corpus, cache, building=True)
    require(batch in (1,2,4,8,16,32), "invalid teacher batch")
    train,pin = _training(plan, corpus)
    total = train["rows"]
    require(total*512 <= 537_000_000 and total % SHARD_ROWS == 0, "unexpected position budget")
    require(shutil.disk_usage(cache.parent).free > space_required(total), "insufficient cache space")
    rows = _array(corpus/"train.npy",(total,5,512),"<i2")
    require(sha256_file(corpus/"train.npy") == train["sha256"], "packed data changed")
    import torch
    from training.kd_cache import write_cache
    require(torch.cuda.device_count() == 1 and "RTX 3070" in torch.cuda.get_device_name(0),
            "expected one 3070")
    device = torch.device("cuda",0)
    net = frozen(library, weights, device)
    start = time.monotonic()
    done = 0
    samples = []

    def predict(x, segment, pos):
        nonlocal done
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
            logits,_ = net(x.to(device),segment.to(device),pos.to(device))
        if done in (0,total//2,total-len(x)):
            valid = np.flatnonzero(rows[done,4])
            for j in np.unique(valid[[0,len(valid)//2,-1]]):
                samples.append((done,int(j),logits[0,int(j)].float().cpu().numpy()))
        done += len(x)
        if done == len(x) or done % SHARD_ROWS == 0:
            elapsed = time.monotonic()-start
            print(json.dumps(dict(rows=done,total=total,seconds=round(elapsed,2),
                        positions_per_second=round(done*512/elapsed),
                        peak_bytes=torch.cuda.max_memory_allocated())), flush=True)
        return logits

    # Publish only after the sampled direct check. The wrapper may pull an
    # artifact only after the job has finished and the manifest is committed.
    work = cache.with_name(cache.name+".checking")
    require(not os.path.lexists(work), "prior cache awaiting reconciliation")
    teacher = dict(model_id=plan["teacher"]["name"], progress=PROGRESS, sha256=TEACHER,
                   source_sha256=MODEL, backend="torch", autocast="bfloat16", batch=batch,
                   torch=str(torch.__version__))
    digest = write_cache(work,rows=rows,logits_fn=predict,k=64,teacher=teacher,
            tokenizer_sha256=data.TOKENIZER_SHA,data_manifest_sha256=pin,
            data_train_sha256=train["sha256"],global_rows=data.GLOBAL_ROWS,vocab=2048,
            teacher_checkpoint=weights,context_policy=data.POLICY,packing_contract=data.PACKING,
            shard_rows=SHARD_ROWS,batch=batch,teacher_mask=rows[:,4])
    require(done == total and digest == sha256_file(work/"cache-manifest.json"),
            "partial teacher pass")
    stats = check_samples(work, _json(read_file(work/"cache-manifest.json")), samples)
    proof = dict(manifest_sha256=digest, source_sha256=MODEL, checkpoint_sha256=TEACHER,
                 data_sha256=pin, targets=train["targets"], positions=total*512,
                 check=stats, seconds=time.monotonic()-start, job=int(os.environ["SLURM_JOB_ID"]),
                 peak_bytes=torch.cuda.max_memory_allocated())
    atomic_json(work/"teacher-proof.json",proof)
    require(not os.path.lexists(cache), "cache destination appeared")
    data._sync(work)
    work.rename(cache)
    data._sync(cache.parent)
    print(json.dumps(proof),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data","cache","library"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--batch",type=int,default=8)
    args = parser.parse_args()
    run(Path(__file__).resolve().parents[1],args.data,args.cache,args.library,args.batch)


if __name__ == "__main__":
    main()
