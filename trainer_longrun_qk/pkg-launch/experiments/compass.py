"""Bind a matched Compass pair to the installed control graph and new data.

All paths and digests are local. This module never submits a job or rewrites
an issued pair. It is safe to import in the torch-free coordinator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tomllib

from n1data import corpus as data, indexed
from n1stack.manifest import RATE_COMMIT
from n1stack.release import no_links, read_file, strict_object, reject_constant
from training.identity import atomic_write, check_arm, run_id_of, sha256_file
from training.kd_identity import CLAMPS

ARMS = ("ce", "kd1")
LOOKS = [4096, 8192, 16384]
LONG_LOOKS = (8192, *range(32768, 490000, 32768), 490000)
TEACHER = "3dae5b65afdd1ded9174ef0f1c5821751c7e97986b46254a8536d9bf04566498"
TEACHER_MODEL = "fbf4a54005bf4259efc4d499927b608ac740ba3c88b3dc572b4efca278335d40"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(raw):
    return json.loads(raw, object_pairs_hook=strict_object, parse_constant=reject_constant)


def _bytes(x):
    return (json.dumps(x, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def _pin(x):
    return isinstance(x, str) and bool(re.fullmatch("[0-9a-f]{64}", x))


def _matches(a, expected, label):
    require(isinstance(a, dict) and all(k in a and _bytes(a[k]) == _bytes(v)
            for k,v in expected.items()), "incompatible "+label)


def recipe(root):
    plan = tomllib.loads(read_file(root/"compass.toml").decode())
    _matches(plan, dict(name="n1-compass", candidate="n1.compass.32x3-kd1", base="ctrl",
                        updates=data.LIMIT, looks=LOOKS, seed=73, variants=dict(ce=0., kd1=1.)), "study")
    require(set(plan) == {"name","candidate","base","updates","looks","seed","variants",
                          "data_manifest_sha256","route_clamp","engram_o4_bits","data","teacher"},
            "unknown study fields")
    require(_pin(plan["data_manifest_sha256"]), "unsealed data manifest")
    require(type(plan["route_clamp"]) is float and plan["route_clamp"] in CLAMPS
            and type(plan["engram_o4_bits"]) is int and plan["engram_o4_bits"] in (18,20),
            "unsupported routing or bank geometry")
    _matches(plan, {"data":dict(context=512, packing=data.PACKING, context_policy=data.POLICY,
              global_rows=data.GLOBAL_ROWS, micro_rows=16, carry=0)}, "paired document policy")
    t = plan["teacher"]
    _matches(t, dict(name="ctxpilot-ext-c512-step34043", sha256=TEACHER, vocab=2048, topk=64,
                   temperature=1., renorm_topk=False), "teacher")
    require(len(t) == 7 and Path(t["checkpoint"]).is_absolute(), "teacher path or fields")
    return plan


def _locations(root, corpus, cache, *, building=False, pending=False):
    machine = tomllib.loads(read_file(root.parent/"config/machine.toml").decode())
    base = Path(machine["compass"]["root"])
    for path in ((base, corpus) if cache is None else (base, corpus, cache)):
        require(path.is_absolute() and path.resolve() == path and
                (path.is_dir() or ((building or pending) and path == cache and path.parent.is_dir())),
                "use normalized, real Compass artifact directories")
        no_links(path)
    if cache is None:
        require(not building and not pending and corpus == base/"mcore-c512-v1"
                and not os.path.lexists(corpus/"INCOMPLETE"),
                "expected the sealed long cut in the Compass root")
        return
    require(base in corpus.parents and base in cache.parents and corpus != cache
            and corpus not in cache.parents and cache not in corpus.parents,
            "data and cache must each have a directory inside the profile root")
    require(not building or not os.path.lexists(cache), "cache destination already exists")
    require(not any(os.path.lexists(p/"INCOMPLETE") for p in (corpus,cache)),
            "incomplete artifact")


def _training(plan, corpus):
    d_raw = read_file(corpus/"manifest.json")
    d = _json(d_raw)
    count = data.LIMIT * data.GLOBAL_ROWS
    _matches(d, dict(format="compass-c512-v1", tokenizer_sha256=data.TOKENIZER_SHA,
                     source_manifest_sha256=data.SOURCE_SHA, exclusion_manifest_sha256=data.HOLDOUT_SHA,
                     seed=data.SEED, context=512, steps=data.LIMIT, rows_per_step=data.GLOBAL_ROWS,
                     packing=data.PACKING, context_policy=data.POLICY, carry=plan["data"]["carry"]),
             "training manifest")
    train = d["train"]
    require(type(train["rows"]) is int and type(train["targets"]) is int and
            train["rows"] == count and _pin(train["sha256"]) and
            0 < train["targets"] <= count*512 and set(train["mix"]) == set(data.SOURCES) and
            set(d["sources"]) == set(data.SOURCES), "invalid training counts or sources")
    for field in ("rows","targets"):
        require(sum(r[field] for r in train["mix"].values()) == train[field], "source totals disagree")
    for name, source in d["sources"].items():
        require(_pin(source["train"]["sha256"]) and source["held"] and
                all(_pin(f["sha256"]) for f in source["held"]), "source digest missing")
        m = train["mix"][name]
        require(all(type(m[key]) is int and m[key] >= 0 for key in
                    ("carried","targets","rows","padding","targets_with_128_prior"))
                and _pin(m["lineage_sha256"]) and m["carried"] == 0 and
                m["targets"] + m["padding"] == m["rows"]*512 and
                0 < m["targets_with_128_prior"] <= m["targets"], "missing genuine document history")
    require(plan["data_manifest_sha256"] == _sha(d_raw), "pack differs from study")
    require(train["targets"] >= int(.99 * count * 512), "excessive padding")
    return train, _sha(d_raw)


def _array(path, dimensions, dtype):
    """Validate .npy allocation and encoding without reading a whole tensor."""
    import numpy as np
    no_links(path)
    require(path.is_file(), "missing array " + path.name)
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    require(isinstance(a, np.memmap) and a.shape == dimensions and
            a.dtype == np.dtype(dtype) and a.flags.c_contiguous and
            a.offset + a.nbytes == path.stat().st_size, "wrong array layout "+path.name)
    return a


def _shapes(n, k):
    return dict(topk_idx=((n,512,k),"<i2"), topk_prob=((n,512,k),"<f4"),
                tail_prob=((n,512),"<f4"), row_digest=((n,32),"u1"),
                teacher_mask=((n,512),"u1"))


def _verify_storage(corpus, cache, train, manifest, *, deep):
    """Hash once before issuance. Recheck layouts on every coordinator entry."""
    import numpy as np
    from training.kd_packing import check_packing, row_digests
    file = corpus/"train.npy"
    rows = _array(file, (train["rows"],5,512), "<i2")
    if deep:
        require(sha256_file(file) == train["sha256"], "packed training digest differs")
    counted = 0
    for sh in manifest["shards"]:
        arrays = {}
        for key, (shape, dtype) in _shapes(sh["rows"],manifest["topk"]).items():
            spec = sh["files"][key]
            p = cache/spec["file"]
            arrays[key] = _array(p, shape, dtype)
            if deep:
                require(sha256_file(p) == spec["sha256"], "cache digest differs "+p.name)
        if not deep:
            continue
        for j in range(0, sh["rows"], 512):
            n = min(512, sh["rows"]-j)
            first = sh["first_row"] + j
            part = rows[first:first+n]
            counts = check_packing(part, data.PACKING)
            require(counts["unsupervised_live"] == 0 and int(part[:,:2].max()) < 2048,
                    "wrong context policy or vocabulary")
            require(np.array_equal(arrays["teacher_mask"][j:j+n], part[:,4]),
                    "teacher coverage differs from valid targets")
            require(np.array_equal(arrays["row_digest"][j:j+n], row_digests(part)),
                    "teacher rows disagree with packing")
            counted += counts["supervised"]
    require(not deep or counted == train["targets"], "teacher target count differs")


def _inputs(plan, corpus, cache, *, deep=False):
    from training.kd_packing import convention_ok
    train, data_pin = _training(plan, corpus)
    count = train["rows"]
    k_raw = read_file(cache/"cache-manifest.json")
    k = _json(k_raw)
    _matches(k, dict(format="n1kd-cache-v3", context_policy=data.POLICY, context=512,
                     tokenizer_sha256=data.TOKENIZER_SHA, data_manifest_sha256=data_pin,
                     data_train_sha256=train["sha256"], rows=count, global_rows=data.GLOBAL_ROWS,
                     updates=data.LIMIT, topk=plan["teacher"]["topk"], vocab=2048, temperature=1.), "KD cache")
    _matches(k["teacher"], dict(sha256=TEACHER, source_sha256=TEACHER_MODEL,
             convention="position t predicts y[t]"), "teacher checkpoint")
    probe = k.get("convention_probe", {})
    require(set(probe) == {"0","-1","1"} and all(type(x) in (float,int) and
            0. <= x <= 1. for x in probe.values()) and convention_ok(probe),
            "missing or shifted teacher alignment probe")
    _matches(k["packing"], {"contract": data.PACKING}, "teacher packing")
    _matches(k["packing"]["counts"], dict(rows=count, supervised=train["targets"],
              unsupervised_live=0, padding=count*512-train["targets"]), "teacher coverage")
    expected = 0
    names = set()
    for shard in k["shards"]:
        require(shard["first_row"] == expected and type(shard["rows"]) is int and
                shard["rows"] > 0 and shard["rows"] % data.GLOBAL_ROWS == 0, "noncontiguous cache")
        require(set(shard["files"]) == {"topk_idx","topk_prob","tail_prob","row_digest","teacher_mask"},
                "missing teacher arrays")
        for spec in shard["files"].values():
            name = spec["file"]
            require(name not in names and Path(name).name == name and name.endswith(".npy") and _pin(spec["sha256"])
                    and (cache/name).is_file() and not (cache/name).is_symlink()
                    and (cache/name).stat().st_size == spec["bytes"] > 0, "missing or altered cache shard")
            names.add(name)
        expected += shard["rows"]
    require(expected == count, "short cache")
    proof = _json(read_file(cache/"teacher-proof.json"))
    _matches(proof, dict(manifest_sha256=_sha(k_raw), source_sha256=TEACHER_MODEL,
             checkpoint_sha256=TEACHER, data_sha256=data_pin, targets=train["targets"],
             positions=count*512), "direct teacher proof")
    check = proof.get("check", {})
    require(type(proof.get("job")) is int and proof["job"] > 0 and
            type(check.get("positions")) is int and check["positions"] >= 3 and
            type(check.get("max_abs_error")) in (int, float) and
            0 <= check["max_abs_error"] <= 2.e-6, "invalid direct teacher proof")
    _verify_storage(corpus,cache,train,k,deep=deep)
    return data_pin, _sha(k_raw)


def _screen(root, name, plan):
    """Validate a one-factor screen, keeping the full control schedule."""
    require(isinstance(name, str) and name != "none" and re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name),
            "invalid screen name")
    screens = tomllib.loads(read_file(root/"screens.toml").decode())
    spec = screens.get(name)
    require(isinstance(spec, dict), "unknown or invalid screen")
    require(plan["route_clamp"] == 1.0 and plan["engram_o4_bits"] == 18,
            "screen requires the original Compass control")
    if name in ("ratefixed","ratedecay","rate05fixed","rate05decay"):
        prefix = "rate05" if name.startswith("rate05") else "rate"
        fixed = dict(trainer_commit=RATE_COMMIT, route_rate=0.001, stop_after=LOOKS[0])
        if prefix == "rate05":
            fixed["route_clamp"] = 0.5
        decay = dict(fixed, decay_start=LOOKS[0]//2, decay_end=LOOKS[0])
        require(_bytes(screens.get(prefix + "fixed")) == _bytes(fixed)
                and _bytes(screens.get(prefix + "decay")) == _bytes(decay),
                "unsupported screen settings for rate comparison")
    else:
        require(name == "clamp05" and _bytes(spec) == _bytes(dict(route_clamp=0.5,stop_after=LOOKS[0])),
                "unsupported screen settings for clamp")
    return dict(name=name, **spec)


def _sustained(root, corpus, *, deep):
    """Reuse the verified control graph and release, with a separately pinned schedule."""
    _locations(root, corpus, None)
    raw = read_file(root/"long.toml")
    plan = tomllib.loads(raw.decode())
    expected = dict(name="n1-compass", candidate="n1.compass.32x3-long", seed=73,
                    updates=LONG_LOOKS[-1], checkpoint_every=8192, looks=list(LONG_LOOKS),
                    engram_o4_bits=18, data_manifest_sha256=plan["data_manifest_sha256"],
                    optimizer=dict(name="muon", schedule="wsd", lr=0.0016,
                                   lr_final=0., warmup=256, start_step=1),
                    data=dict(context=512, global_rows=64, micro_rows=16, carry=0,
                              packing=indexed.PACKING, context_policy=data.POLICY,
                              eos_inputs="exclude-from-routing",
                              random_seed=plan["data"]["random_seed"],
                              megatron=indexed.checked_options(plan["data"]["megatron"])))
    _matches(plan, expected, "long recipe")
    require(set(plan) == set(expected) | {"route_clamp", "engram_lr"}
            and set(plan["optimizer"]) == set(expected["optimizer"])
            and set(plan["data"]) == set(expected["data"])
            and type(plan["route_clamp"]) is float and plan["route_clamp"] in (0.5, 1.)
            and type(plan["engram_lr"]) is float and plan["engram_lr"] in (1., 5.),
            "invalid long recipe controls")
    payload = read_file(corpus/"manifest.json")
    require(_sha(payload) == plan["data_manifest_sha256"], "wrong indexed corpus manifest")
    require(type(plan["data"]["random_seed"]) is int and 0 <= plan["data"]["random_seed"] < 2**32,
            "invalid document shuffle seed")
    indexed.verify(corpus, _json(payload), deep=deep)
    base = check_arm(root/"inputs/ctrl")
    ref = base["resolved"]
    require(base["arm"] == "ctrl" and ref["seed"] == plan["seed"], "wrong long base")
    resolved = dict(ref, study=plan["name"], candidate=plan["candidate"], variant="ce",
                    updates=plan["updates"], optimizer=plan["optimizer"], looks=plan["looks"],
                    data_sha=_sha(payload), study_sha256=_sha(raw),
                    data=dict(plan["data"], path=str(corpus), order="native-shuffle"),
                    execution=dict(ref["execution"], checkpoint_every=plan["checkpoint_every"]),
                    env=dict(ref["env"], T64_ROUTE_CLAMP=str(plan["route_clamp"]),
                             T64_ENGRAM_LR=str(plan["engram_lr"]),
                             T64_ENGRAM_O4_BITS=str(plan["engram_o4_bits"])))
    resolved.pop("run_id")
    index = dict(format=3, base_id=base["run_id"], common_sha256=_sha(_bytes(resolved)),
                 data=str(corpus), sustained=True)
    pair = _sha(_bytes(index))
    resolved["pair"] = pair
    resolved["run_id"] = run_id_of(resolved)
    return pair, {"pair.json":_bytes(index), "ce/model.keras.json":base["graph"],
                  "ce/resolved.json":_bytes(resolved)}


def build(root, corpus, cache, *, deep=False, ce_only=False, screen=None, sustained=False):
    """Produce both arm directories in memory using one checked common recipe."""
    from training.kd_identity import VERSION, canonical_config_sha256
    if sustained:
        require(ce_only and screen is None and cache is None, "long runs must be ordinary and cache-free")
        return _sustained(root, corpus, deep=deep)
    require(cache is not None, "Compass screens require a cache location")
    plan = recipe(root)
    if screen is not None:
        require(ce_only, "screens are ordinary-only")
        spec = _screen(root, screen, plan)
    _locations(root, corpus, cache, pending=ce_only)
    if ce_only:
        train, data_pin = _training(plan, corpus)
        _array(corpus/"train.npy",(train["rows"],5,512),"<i2")
        if deep:
            require(sha256_file(corpus/"train.npy") == train["sha256"],"packed training digest differs")
    else:
        data_pin, cache_pin = _inputs(plan,corpus,cache,deep=deep)
    base = check_arm(root/"inputs/ctrl")
    require(base["arm"] == "ctrl" and base["resolved"]["seed"] == plan["seed"], "wrong base")
    teacher, policy = plan["teacher"], plan["data"]
    ref = base["resolved"]
    common = dict(ref, study=plan["name"], seed=plan["seed"], updates=plan["updates"],
                  study_sha256=_sha(read_file(root/"compass.toml")),
                  env=dict(ref["env"], T64_ROUTE_CLAMP=str(plan["route_clamp"]),
                           T64_ENGRAM_O4_BITS=str(plan["engram_o4_bits"])),
                  execution=dict(ref["execution"], checkpoint_every=4096),
                  data=dict(policy, path=str(corpus), order="manifest-order"),
                  data_sha=data_pin)
    common.pop("run_id")
    if screen is not None:
        common["screen"] = spec
        if "route_clamp" in spec:
            common["env"]["T64_ROUTE_CLAMP"] = str(spec["route_clamp"])
        if "route_rate" in spec:
            # The library has a Git commit but no annotated release tag. Use its
            # exact revision as the ref instead of claiming an older trainer tag.
            common["model"] = dict(ref["model"],commit=RATE_COMMIT,tag=RATE_COMMIT)
            common["env"]["T64_ROUTE_RATE"] = str(spec["route_rate"])
            if "decay_start" in spec:
                common["env"].update(T64_ROUTE_RATE_DECAY_START=str(spec["decay_start"]),
                                     T64_ROUTE_RATE_DECAY_END=str(spec["decay_end"]))
    # The ordinary run is independent of the time the frozen teacher finishes.
    # Only the KD run ID includes the pinned distributions and semantic digest.
    index = dict(format=2, base_id=base["run_id"], common_sha256=_sha(_bytes(common)),
                 data=str(corpus), cache=str(cache))
    if screen is not None:
        index["screen"] = screen
    pair = _sha(_bytes(index))
    files = {"pair.json":_bytes(index)}
    for side in (("ce",) if ce_only else ARMS):
        settings = dict(common, pair=pair, variant=side)
        if side == "kd1":
            treatment = dict(version=VERSION, weight=plan["variants"]["kd1"],
                         temperature=teacher["temperature"], renorm_topk=teacher["renorm_topk"],
                         overlap_prefix=0, context_policy=policy["context_policy"], packing=policy["packing"],
                         cache_manifest_sha256=cache_pin, teacher_sha256=teacher["sha256"],
                         carry=policy["carry"], clamp=plan["route_clamp"])
            semantic = canonical_config_sha256(**treatment, topk=teacher["topk"])
            kd = _bytes(dict(treatment, cache_dir=str(cache), teacher_checkpoint=teacher["checkpoint"],
                         tokenizer_sha256=data.TOKENIZER_SHA, vocab=teacher["vocab"]))
            files["kd1/kd.json"] = kd
            settings["distillation"] = dict(config_sha256=semantic, file_sha256=_sha(kd))
        settings["run_id"] = run_id_of(settings)
        files[side+"/model.keras.json"] = base["graph"]
        files[side+"/resolved.json"] = _bytes(settings)
    return pair, files


def verify_pair(arm_dir, root):
    """No GPU, imports of trainer code or implicit historical fallback."""
    arm_dir, root = Path(arm_dir), Path(root)
    directory = arm_dir.parent
    require(arm_dir.name in ARMS and directory.parent == root.parent/"compass", "outside Compass")
    no_links(directory)
    index = _json(read_file(directory/"pair.json"))
    ce_only = not os.path.lexists(directory/"kd1")
    require(not ce_only or arm_dir.name == "ce", "KD arm is not published")
    sustained = index.get("sustained") is True
    pair, expected = build(root, Path(index["data"]), None if sustained else Path(index["cache"]),
                           ce_only=ce_only, screen=index.get("screen"), sustained=sustained)
    require(pair == directory.name, "wrong pair identifier")
    for path, content in expected.items():
        no_links(directory/path)
        require(read_file(directory/path) == content, "binding differs at "+path)
    require(not os.path.lexists(directory/"ce/kd.json"), "CE arm cannot take a teacher file")
    for side in (("ce",) if ce_only else ARMS):
        check_arm(directory/side)


def publish(root, corpus, cache, *, ce_only=False, screen=None, sustained=False):
    pair, files = build(root,corpus,cache,deep=True,ce_only=ce_only,screen=screen,sustained=sustained)
    parent = root.parent/"compass"
    parent.mkdir(exist_ok=True)
    no_links(parent)
    final = parent/pair
    if not final.exists():
        work = parent/(pair+".partial")
        work.mkdir(mode=0o700)
        for name, raw in files.items():
            atomic_write(work/name,raw)
        data._sync(work)
        if final.exists():
            raise FileExistsError(final)
        work.rename(final)
        data._sync(parent)
    elif not ce_only and not os.path.lexists(final/"kd1"):
        verify_pair(final/"ce",root)
        work = final/"kd1.partial"
        work.mkdir(mode=0o700)
        for name, raw in files.items():
            if name.startswith("kd1/"):
                atomic_write(work/Path(name).name, raw)
        data._sync(work)
        work.rename(final/"kd1")
        data._sync(final)
    verify_pair(final/"ce",root)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--sustained", action="store_true", help="fresh long CE schedule")
    parser.add_argument("--screen", help="named ordinary-only variant in screens.toml")
    parser.add_argument("--ce-only",action="store_true",help="issue just the ordinary arm while targets are prepared")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    from experiments.deployment import verify_install
    verify_install(root, root.parent, compass=True)
    print(publish(root, args.data.absolute(), args.cache.absolute() if args.cache else None,
                  ce_only=args.ce_only, screen=args.screen, sustained=args.sustained).name)


if __name__ == "__main__":
    main()
