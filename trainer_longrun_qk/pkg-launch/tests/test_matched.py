"""Invented, short S1 packs. No tokenizer assets, dataset indexes or checkpoints needed."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from n1data import matched
from training import longrun
from training.identity import atomic_json, check_arm, check_data, run_id_of, sha256_file


def pack(root, start=0, rows=128, prefix=None):
    root.mkdir()
    ptr = np.arange(0, 2 * rows + 1, 2, dtype="<u4")
    members = np.zeros((2 * rows, 3), dtype="<u4")
    members[:, 0] = np.arange(2 * start, 2 * (start + rows))
    members[:, 2] = 7
    np.save(root / "row_ptr.npy", ptr)
    np.save(root / "members.npy", members)
    for key, v in matched.VOCABS.items():
        ids = np.zeros((rows, 512), dtype="<u2")
        first = [18, 2057] if key == "klm4k" else [v.size - 1]
        tokens = [*first, v.eos, 19, 9, v.eos]
        ids[:, :len(tokens)] = tokens
        ids[:, 0] -= np.arange(start, start + rows, dtype="<u2") // 64
        np.save(root / f"{key}.ids.npy", ids)
        np.save(root / f"{key}.lengths.npy", np.tile(np.array([len(first) + 1, 3], "<u2"), rows))
    meta = dict(format=matched.PACKING, rows=rows, start_row=start, source_sha256="a"*64,
                stream_sha256=("b" if start else "c")*64, prefix_sha256=prefix,
                tokenizers={k: v.sha256 for k, v in matched.VOCABS.items()},
                files={f.name: sha256_file(f) for f in root.glob("*.npy")})
    atomic_json(root / "manifest.json", meta)
    return dict(path=str(root), manifest_sha256=sha256_file(root / "manifest.json"))


def arm(root, spec, key="klm4k"):
    recipe = dict(parent_step=None, looks=[1], stop=1, checkpoint_every=1,
                  env=dict(T64_CONTEXT=512, T64_DENSE_ARCH="s1", T64_ENGRAM_O3_BITS=15),
                  matched=dict(spec, tokenizer=key))
    root.mkdir()
    atomic_json(root / "next.json", recipe)
    longrun.prepare(longrun.PACKAGE / "inputs/ctrl", root / "next.json", root)
    return check_arm(root / "arm")


def test_profile_preparation(tmp_path):
    from experiments.matched_profile import prepare_profiles
    from training.fit import parser

    base = tmp_path / "s1"
    recipe = base / "next.json"
    atomic_json(recipe, dict(parent_step=None, looks=[2048], stop=2048,
                env=dict(T64_DENSE_ARCH="s1", T64_ENGRAM_O3_BITS=15, T64_CONTEXT=512)))
    longrun.prepare(longrun.PACKAGE / "inputs/ctrl", recipe, base)
    root = tmp_path / "probe"
    prepare_profiles(base / "arm", root)
    for key in matched.VOCABS:
        args = parser().parse_args(["--world", "1", "--arm-dir", str(root / key / "arm"),
                                    "--data", str(root / "synthetic"), "--output", str(root / key / "run"),
                                    "--l1", str(longrun.L1), "--stop-after", "32"])
        resolved = check_arm(args.arm_dir)["resolved"]
        assert resolved["looks"] == [args.stop_after] and resolved["data"]["micro_rows"] == 16
        rows = matched.MatchedRows(args.data, key, 2048)
        assert rows[30*64:31*64][:, 4].sum() == 64 * 510
    assert "T64_VOCAB_SIZE" not in check_arm(base / "arm")["resolved"]["env"]


def test_one_schedule_two_maps(tmp_path):
    source = tmp_path / "source"
    spec = pack(source)
    k = arm(tmp_path / "k", spec)
    p = arm(tmp_path / "p", spec, "pyra16k")
    assert k["run_id"] != p["run_id"] and k["binding_sha"] != p["binding_sha"]
    for item, key in ((k, "klm4k"), (p, "pyra16k")):
        resolved = item["resolved"]
        v = matched.vocabulary(resolved)
        assert resolved["data_sha"] == spec["manifest_sha256"] and v == matched.VOCABS[key]
        facts = check_data(source, resolved)
        assert facts["rows"] == 128 and len(facts["files"]) == 6
        batches = matched.MatchedRows(source, key, facts["rows"])
        x, y, seg, pos, mask = batches[:1][0]
        start = 3 if key == "klm4k" else 2
        assert y[start-2] == v.eos and y[start + 1] == v.eos
        assert x[start-1] == v.eos and y[start-1] == v.pad
        assert seg[start-1:start+4].tolist() == [-1, 1, 1, -1, -1]
        assert pos[start-1:start+4].tolist() == [0, 0, 1, 0, 0]
        assert mask[start-1:start+4].tolist() == [0, 1, 1, 0, 0]
        assert not mask[start+2:].any() and mask.sum() == start + 1
        assert batches[63:65].shape == (2, 5, 512)
        assert (batches[63:65][:, 0, 0].astype(int) == [int(x[0]), int(x[0])-1]).all()
    with pytest.raises(ValueError, match="model and matched"):
        check_data(source, {**k["resolved"], "env": p["resolved"]["env"]})
    with pytest.raises(ValueError, match="full hashes"):
        check_data(source, k["resolved"], full_hash=False)
    with pytest.raises(ValueError, match="matched data"):
        matched.vocabulary(dict(data={}, env=p["resolved"]["env"]))
    np.save(source / "members.npy", np.zeros((256, 3), dtype="<u4"))
    with pytest.raises(ValueError, match="members.npy"):
        check_data(source, k["resolved"])


def test_boundary_validation_and_full_width(tmp_path):
    source = tmp_path / "source"
    pack(source)
    ids = np.load(source / "klm4k.ids.npy", mmap_mode="r+")
    lens = np.load(source / "klm4k.lengths.npy", mmap_mode="r+")
    ids[0, :] = 17
    ids[0, [2, 511]] = 2
    lens[1] = 509
    for row, col, bad in ((1, 0, 0), (2, 1, 1), (3, 2, 8), (4, 7, 42), (5, 0, 4100), (6, 1, 2)):
        ids[row, col] = bad
    lens[14] = 1
    lens[16] = 511
    batches = matched.MatchedRows(source, "klm4k", len(ids))
    x, y, seg, pos, mask = batches[0:1][0]
    assert (x[-1], y[-2], seg[-1], pos[-2], mask.sum()) == (2, 2, -1, 507, 510)
    for i in range(1, 9):
        with pytest.raises(ValueError, match="Matched (token|member)"):
            batches[i:i+1]


def test_no_relabel_or_cursor_change(tmp_path):
    spec = pack(tmp_path / "prefix")
    parent = arm(tmp_path / "arm", spec)["resolved"]
    suffix = pack(tmp_path / "tail", start=128, rows=64, prefix=spec["manifest_sha256"])
    parent["looks"] = [1, 3]
    for change in (dict(tokenizer="pyra16k"), dict(manifest_sha256="e"*64), {}):
        with pytest.raises(ValueError):
            matched.bind(parent, {**suffix, "tokenizer": "klm4k", **change}, 1 if change else 2)
    with pytest.raises(ValueError, match="requires its pinned parent"):
        matched.bind(parent, dict(suffix, tokenizer="klm4k"))
