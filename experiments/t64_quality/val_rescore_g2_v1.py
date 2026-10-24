#!/usr/bin/env python3
"""Eval-only rescoring of finished G2 (general-view) T64-CS runs on one FIXED validation set.

Variant of val_rescore_v1.py: also honours general_root / general_view_train / general_view_val
from run_meta args (as train_t64cs.main() does), tolerates defaulted arch flags added after a
run started, and builds the (slow) sampler once per distinct data config, re-seeding it per run
(validate seeds only from sampler.seed).


train_t64cs.py scores final val NLL with a sampler seeded by the *training* seed
and --val-seqs sequences, so runs with different --seed see different val sets.
This tool rebuilds each run's model and v2 sampler exactly as train_t64cs.main()
does (from run_meta.json["args"]), but seeds the sampler with --val-seed, loads
final.pt strictly, and runs train_t64cs.validate() unchanged for every family.

Read-only on run dirs; no training. Fails closed on missing/inconsistent files.
`--check-train-val` instead rescores with the run's own seed and val_seqs and
asserts the result reproduces receipt.json final_val within --tolerance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.train_t64cs import (
    _LightTokenizer, load_locked_eval_exclusions, normalize_tokenizer_dir, sampler_exclusions_for_general_root,
    validate)
from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import FIXTURE_SHA as LOCKED_EVAL_FIXTURE_SHA256
from experiments.t64_quality.v2_training_adapter import (
    V2TrainerSamplerAdapter, resolve_extra_roots, sha256, verify_compiled_v2, verify_superset_root)
from experiments.t64_quality.training_mix import apply_fact_exposure_multiplier


def _none(s):
    return None if s in (None, "None") else s


def _extra_roots(s):
    s = _none(s)
    if s is None:
        return None
    roots = re.findall(r"""Path\((['"])(.*?)\1\)""", s)
    if not roots:
        raise ValueError("cannot parse extra_corpus_root: " + s)
    return [Path(r[1].replace("\\\\", "\\")) for r in roots]


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


_SAMPLERS = {}

# Data-sampler args only (not arch, steps, tokenizer). Used by --sampler-from for corpus-free
# --window-replay runs (run_meta v2_corpus_root None), which cannot rebuild the G2-val sampler alone.
SAMPLER_KEYS = ("v2_corpus_root", "seq_len", "mix", "fact_exposure_mult", "extra_corpus_root",
                "locked_eval_audit_root", "locked_eval_arm", "locked_eval_recipe", "policy_exclusion_list",
                "policy_exclusion_sha256", "training_order_file", "general_root", "general_view_train",
                "general_view_val")


def _overlay_sampler_args(a, ref_args):
    """Copy of run args `a` with the SAMPLER_KEYS taken from the reference run's args.

    Fails closed if the reference has no v2 corpus, or the two runs differ in tokenizer or seq_len
    (the score would not be on the same tokens)."""
    if _none(ref_args.get("v2_corpus_root")) is None:
        raise ValueError("--sampler-from run has no v2_corpus_root")
    for k in ("tokenizer", "seq_len"):
        if str(a.get(k)) != str(ref_args.get(k)):
            raise ValueError(f"--sampler-from {k} differs: run {a.get(k)!r} vs reference {ref_args.get(k)!r}")
    out = dict(a)
    out.update({k: ref_args[k] for k in SAMPLER_KEYS if k in ref_args})
    return out


def _get_sampler(a, meta_seed_unused, seed, tokenizer, tok_path, left_ctx_len):
    key = json.dumps({k: a.get(k) for k in (
        "v2_corpus_root", "seq_len", "mix", "fact_exposure_mult", "extra_corpus_root", "locked_eval_audit_root",
        "locked_eval_arm", "locked_eval_recipe", "policy_exclusion_list", "training_order_file", "general_root",
        "general_view_train", "general_view_val", "tokenizer", "data_dir")} | {"lcl": left_ctx_len}, sort_keys=True)
    if key in _SAMPLERS:
        _SAMPLERS[key].seed = seed
        return _SAMPLERS[key]
    v2_root = Path(a["v2_corpus_root"])
    seq_len = int(a["seq_len"])
    mix = {k: float(v) for k, v in (kv.split("=") for kv in a["mix"].split(","))}
    fem = float(a.get("fact_exposure_mult", 1.0))
    if fem != 1.0:
        mix, _ = apply_fact_exposure_multiplier(mix, fem)
    extra = resolve_extra_roots(_extra_roots(a.get("extra_corpus_root")), tok_path / "tokenizer.json")
    verify_compiled_v2(v2_root, tok_path / "tokenizer.json")
    groot = _none(a.get("general_root"))
    gtrain, gval = _none(a.get("general_view_train")), _none(a.get("general_view_val"))
    if groot is not None:
        if gtrain is None or gval is None:
            raise ValueError("general_root requires general_view_train and general_view_val")
        groot, gtrain, gval = Path(groot), Path(gtrain), Path(gval)
        verify_superset_root(groot, tok_path / "tokenizer.json",
                             expected_locked_eval_fixture_sha256=LOCKED_EVAL_FIXTURE_SHA256)
    exclusions, pinned = load_locked_eval_exclusions(
        Path(a["locked_eval_audit_root"]), a["locked_eval_arm"],
        Path(a["locked_eval_recipe"]) if _none(a.get("locked_eval_recipe")) else None)
    exclusions = sampler_exclusions_for_general_root(exclusions, groot)
    if sha256(v2_root / "build_manifest.json") != pinned:
        raise ValueError("v2 corpus manifest does not match locked-eval audit pin")
    pol = _none(a.get("policy_exclusion_list"))
    if pol is not None:
        from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import merge_policy_exclusions
        exclusions = merge_policy_exclusions(exclusions, Path(pol), a["policy_exclusion_sha256"], pinned)
    family_roots = {f: v[0] for f, v in extra.items()}
    if groot is not None:
        family_roots["general"] = groot
    sampler = V2TrainerSamplerAdapter(
        v2_root, seq_len, mix, tokenizer.eos_token_id, len(tokenizer), seed,
        exclusions=exclusions, family_roots=family_roots or None,
        view_indices_train=({"general": gtrain} if groot is not None else None),
        view_indices_val=({"general": gval} if groot is not None else None),
        training_order_path=(Path(a["training_order_file"]) if _none(a.get("training_order_file")) else None),
        **({"left_ctx_len": left_ctx_len} if left_ctx_len != 2 else {}))
    _SAMPLERS[key] = sampler
    return sampler


def build_and_score(run_dir: Path, seed: int, val_seqs: int, batch_size: int, device: torch.device,
                    sampler_from: Path | None = None):
    for name in ("run_meta.json", "final.pt", "receipt.json"):
        if not (run_dir / name).is_file():
            raise FileNotFoundError(f"{run_dir / name} missing")
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    a = meta["args"]
    if sampler_from is not None:
        ref = json.loads((sampler_from / "run_meta.json").read_text(encoding="utf-8"))["args"]
        a = _overlay_sampler_args(a, ref)
    if _none(a.get("v2_corpus_root")) is None:
        raise ValueError("only v2-corpus runs are supported (pass --sampler-from for corpus-free replay runs)")
    seq_len = int(a["seq_len"])
    qat_bits = int(a.get("qat_bits", 4))
    tok_path = normalize_tokenizer_dir(Path(a.get("tokenizer") or str(Path(a["data_dir"]) / "tokenizer")))
    tokenizer = _LightTokenizer(tok_path)
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    apply_qat_bits(qat_bits)
    cfg = T64CSConfig(vocab_size=len(tokenizer), max_seq_len=max(512, seq_len), **json.loads(a["arch"]))
    import dataclasses as _dc
    cfg_d = json.loads(json.dumps(_dc.asdict(cfg)))
    for f in _dc.fields(T64CSConfig):  # tolerate defaulted flags added after the run started
        if f.name not in meta["arch_config"] and f.default is not _dc.MISSING and cfg_d.get(f.name) == f.default:
            cfg_d.pop(f.name)
    if cfg_d != meta["arch_config"]:
        from experiments.t64_quality.t64cs_hybrid import footprint_report
        if json.loads(json.dumps(footprint_report(cfg)["config"])) != meta["arch_config"]:
            raise ValueError("reconstructed arch config differs from run_meta arch_config")
    model = T64CSHybrid(cfg).to(device)
    ck = torch.load(run_dir / "final.pt", map_location=device, weights_only=False)
    if ck.get("arch_config") != meta["arch_config"]:
        raise ValueError("checkpoint arch_config differs from run_meta")
    if int(ck.get("qat_bits", 4)) != qat_bits:
        raise ValueError("checkpoint qat_bits differs from run_meta")
    if ck["step"] != int(a["steps"]):
        raise ValueError(f"final.pt step {ck['step']} != steps {a['steps']}")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    if ck.get("qat_enabled"):
        model.enable_qat(True)  # training validated the final model with QAT on
    left_ctx_len = max(2, max(cfg.engram_v2.get("orders", (2, 3))) - 1) if cfg.engram_v2 else 2
    sampler = _get_sampler(a, None, seed, tokenizer, tok_path, left_ctx_len)
    res = validate(model, sampler, device, val_seqs, batch_size)
    return res, meta, _file_sha256(run_dir / "final.pt"), bool(ck.get("qat_enabled"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, action="append", required=True)
    ap.add_argument("--val-seed", type=int, default=1996)
    ap.add_argument("--val-seqs", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="also write <out-dir>/g2val_<arm>.json per run as it finishes")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--check-train-val", action="store_true",
                    help="rescore with each run's own seed and val_seqs; assert match with receipt.json final_val")
    ap.add_argument("--tolerance", type=float, default=0.002)
    ap.add_argument("--sampler-from", type=Path, default=None,
                    help="run dir whose run_meta supplies the data-sampler args (corpus-free replay runs); "
                         "arch, steps and checkpoint still come from each --run-dir")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    results, failed = [], False
    for rd in args.run_dir:
        t0 = time.time()
        meta_args = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))["args"]
        if args.check_train_val:
            seed, nseq = int(meta_args["seed"]), int(meta_args["val_seqs"])
        else:
            seed, nseq = args.val_seed, args.val_seqs
        res, meta, sha, qat = build_and_score(rd, seed, nseq, args.batch_size, device, args.sampler_from)
        rec = {"run_dir": str(rd), "sampler_from": str(args.sampler_from) if args.sampler_from else None, "checkpoint_sha256": sha, "val_seed": seed, "val_seqs": nseq,
               "qat_enabled_in_checkpoint": qat, "mode": "check_train_val" if args.check_train_val else "fixed_set",
               "elapsed_s": round(time.time() - t0, 1), **res}
        receipt = json.loads((rd / "receipt.json").read_text(encoding="utf-8"))
        if receipt.get("checkpoint_sha256") != sha:
            raise ValueError(f"{rd}: final.pt sha256 differs from receipt.json")
        if args.check_train_val:
            rec["receipt_final_val"] = receipt["final_val"]
            rec["max_abs_diff"] = max(abs(res[k] - receipt["final_val"][k]) for k in receipt["final_val"])
            if set(res) != set(receipt["final_val"]) or rec["max_abs_diff"] > args.tolerance:
                rec["check"] = "FAIL"
                failed = True
            else:
                rec["check"] = "PASS"
        print(json.dumps(rec), flush=True)
        results.append(rec)
        if args.out_dir is not None and not args.check_train_val:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            arm = rd.name.removeprefix("longq_G2W1_").removesuffix("_20261013")
            (args.out_dir / f"g2val_{arm}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if failed:
        sys.exit("check-train-val FAILED")


if __name__ == "__main__":
    main()
