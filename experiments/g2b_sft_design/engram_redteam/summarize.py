#!/usr/bin/env python3
"""Reproduce paired confidence intervals and exact touched-bit occupancy."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

import torch


def bootstrap_ci(xs: list[float], trials: int = 5000, seed: int = 1996) -> dict:
    assert xs
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(trials))
    return dict(n=n, mean=statistics.mean(xs),
                ci95=[means[int(0.025 * trials)], means[int(0.975 * trials) - 1]],
                positive=sum(x > 0 for x in xs), negative=sum(x < 0 for x in xs))


def nll_per_item(x: dict) -> dict[str, float]:
    return {r["id"]: r["answer_nats"] / r["answer_tokens"] for r in x["per_item"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("rows", "ablation", "gain", "checkpoint", "output"):
        ap.add_argument("--" + name, required=True, type=Path)
    a = ap.parse_args()
    rows = json.loads(a.rows.read_text())
    ab = json.loads(a.ablation.read_text())
    gain = json.loads(a.gain.read_text())
    ck = torch.load(a.checkpoint, mmap=True, map_location="cpu", weights_only=False)
    state = ck["model_state_dict"]
    touched = {}
    for n, size, start in ((2, 1179649, 0), (3, 1966123, 4)):
        for h in range(4):
            bitmap = state[f"engram.touched{start+h}"]
            assert bitmap.dtype == torch.bool and bitmap.numel() == size
            touched[f"n{n}_head{h}"] = dict(ever_touched=int(bitmap.sum().item()), rows=size)
    all_touched = sum(v["ever_touched"] for v in touched.values())
    all_rows = sum(v["rows"] for v in touched.values())
    table_params = sum(state[f"engram.tables.{i}"].numel() for i in range(8))
    assert table_params == 805317632
    result = dict(schema="engram-redteam-summary-v1",
                  checkpoint_sha256="81bf07a6c02f0086c2978d7c758e6ee64e724da0b8bacd165f2ede053d15d221",
                  checkpoint_step=ck["step"], tokens_seen=ck["tokens_seen"],
                  trained_row_touched=touched,
                  trained_ever_touched_fraction=all_touched/all_rows,
                  total_engram_rows=all_rows,
                  engram_table_parameters=table_params,
                  core_plus_expert_parameters=932100000 - table_params,
                  engram_params_fraction=table_params/932100000,
                  training_unique_tokens=851800000,
                  repeats=ck["tokens_seen"]/851800000,
                  tokens_per_core_param=ck["tokens_seen"]/126800000,
                  tokens_per_engram_param=ck["tokens_seen"]/table_params,
                  mean_uniform_hash_hits_per_row={
                      str(n):ck["tokens_seen"]/size for n,size in ((2,1179649),(3,1966123))},
                  iid_uniform_informative_update_expectation={
                      str(n):ck["step"] * (1-math.exp(-131072/size))
                      for n,size in ((2,1179649),(3,1966123))},
                  sample_coverage={
                      k:{str(order): dict(
                          heads=[dict(occupancy=h["occupied_fraction"],
                                      gini=h["gini_including_unhit"],
                                      aliased_type_fraction=h["distinct_type_alias_fraction"],
                                      colliding_hit_fraction=h["token_hit_alias_fraction"],
                                      histogram=h["sampled_hit_histogram"])
                                 for h in v["orders"][str(order)]["heads"]],
                          types=v["orders"][str(order)]["unique_types"],
                          four_head_alias_fraction=v["orders"][str(order)]["all_head_tuple_alias_fraction"])
                         for order in (2,3)}
                         for k,v in rows["datasets"].items()},
                  table_norms=[dict(order=t["order"], head=t["head"],
                                    mean=t["norm_mean"], median=t["norm_median"],
                                    init_ratio=t["norm_ratio_to_init_mean"],
                                    corr_log_hits=t["corr_log1p_sample_row_hits_norm"],
                                    bins=t["bin_norms"],
                                    sampled_hit_updates_iid=t["sample_hit_rows_expected_updates_if_iid"])
                               for t in rows["tables"]],
                  eval={}, timings_seconds={
                      "row_probe": rows["runtime_seconds"],
                      "ablation_probe": ab["runtime_seconds"],
                      "gain_sweep_probe": gain["runtime_seconds"]})
    for dataset in ("heldout200_subset", "dclm_dev_subset"):
        full = ab["datasets"][dataset]["full"]
        ref = nll_per_item(full)
        out = dict(full_mean_nll=full["mean_item_nll"],
                   full_token_weighted_nll=full["token_weighted_nll"],
                   full_injection=full["injection"],
                   ablations={}, gain_sweep={})
        for mode in ("without_order2", "without_order3", "without_all"):
            x = ab["datasets"][dataset][mode]
            d = nll_per_item(x)
            assert set(d) == set(ref)
            out["ablations"][mode] = dict(mean_nll=x["mean_item_nll"],
                                        token_weighted_nll=x["token_weighted_nll"],
                                        delta_vs_full=bootstrap_ci([d[k]-v for k,v in ref.items()]))
        for alpha, x in gain["datasets"][dataset].items():
            d = nll_per_item(x)
            assert set(d) == set(ref)
            out["gain_sweep"][alpha] = dict(mean_nll=x["mean_item_nll"],
                                          token_weighted_nll=x["token_weighted_nll"],
                                          delta_vs_one=bootstrap_ci([d[k]-v for k,v in ref.items()]))
        result["eval"][dataset] = out
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(f"training rows hit {all_touched}/{all_rows}; Engram params {table_params}")
    for dataset, d in result["eval"].items():
        print(dataset,"full",round(d["full_mean_nll"],4),"gate",round(d["full_injection"]["gate_mean"],4),
              "injection/residual",round(d["full_injection"]["ratio_of_mean_l2"],4))
        for k, v in d["ablations"].items():
            print(" ",k,"delta NLL",round(v["delta_vs_full"]["mean"],4),"CI",
                  [round(x,4) for x in v["delta_vs_full"]["ci95"]])
        for k,v in d["gain_sweep"].items():
            print("  gain",k,"delta NLL",round(v["delta_vs_one"]["mean"],4),"CI",
                  [round(x,4) for x in v["delta_vs_one"]["ci95"]])


if __name__ == "__main__":
    main()
