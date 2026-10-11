#!/usr/bin/env python3
"""Deterministic MoE expert paging frontier: controlled routing, never learned.

Physical expert keys are (group/physical_layer, expert_id), shared across
recurrent passes. Models the actual chronological per-token pass/layer order.
Reported elapsed times are bandwidth-only inequalities, NOT N64 measurements.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import random

from experiments.t64_quality.engram_replay import sample_token_windows
from experiments.t64_quality.hybrid_rdram_ledger_256 import (
    PHYSICAL_PI_FRONTIER_BYTES_PER_SECOND, candidates, ledger,
)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, footprint_report

SD_HYPOTHETICAL_MBPS = (5.0, 10.0, 20.0, 30.0)  # never measured here
CACHE_SLOTS = (0, 2, 4, 5)
CART_SLOTS = (8, 16, 32, 64, 128)
SCENARIOS = ("uniform", "skewed", "sticky", "token_hash", "per_layer_locked")
FIXED_SEED = 0x54464C36
SAFETY_METADATA_PER_EXPERT = 256


def mix64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def picked_pair(seed: int, pool: int) -> tuple[int, int]:
    if pool < 2:
        raise ValueError("Top-2 requires at least two experts")
    a = mix64(seed) % pool
    b = mix64(seed ^ 0xBA74A23D) % (pool - 1)
    b += b >= a
    return int(a), int(b)


def expert_route_events(
    windows: list[tuple[int, ...]], *, scenario: str,
    cfg: T64CSConfig, seed: int = FIXED_SEED,
) -> list[list[tuple[int, int]]]:
    """Returns token -> ordered (physical_layer, expert) requests."""
    if scenario not in SCENARIOS or not cfg.use_moe or cfg.top_k != 2:
        raise ValueError("unsupported simulation scenario/shape")
    rng = random.Random(seed)
    pool = cfg.num_experts
    if pool < 2:
        raise ValueError("Top-2 requires two distinct experts")
    streams = []
    layers = cfg.n_groups * cfg.n_physical_layers
    persistent = [picked_pair(mix64(seed ^ layer), pool)
                  for layer in range(layers)]
    for sequence in windows:
        # Reset synthetic router state across unrelated conversations.
        previous = list(persistent)
        previous_pass = {}
        for pos, token in enumerate(sequence):
            events = []
            for group in range(cfg.n_groups):
                for rep in range(cfg.loops):
                    for phys in range(cfg.n_physical_layers):
                        layer = group * cfg.n_physical_layers + phys
                        step = group * cfg.loops * cfg.n_physical_layers + rep * cfg.n_physical_layers + phys
                        nonce = mix64(seed ^ (pos << 16) ^ (step << 32) ^ rng.getrandbits(32))
                        if scenario == "uniform":
                            pair = picked_pair(nonce, pool)
                        elif scenario == "skewed":
                            # 85% of picks come from a four-expert hot subset.
                            hot = min(pool, 4)
                            if rng.random() < 0.85:
                                pair = picked_pair(nonce, hot)
                            else:
                                pair = picked_pair(nonce, pool)
                        elif scenario == "sticky":
                            # Layer-specific selection repeats at each token with 80% probability;
                            # separate passes can choose different keys.
                            state_key = (layer, rep)
                            old = previous_pass.get(state_key)
                            if old is not None and rng.random() < 0.8:
                                pair = old
                            else:
                                pair = picked_pair(nonce, pool)
                            previous_pass[state_key] = pair
                        elif scenario == "per_layer_locked":
                            # Hypothetical separate route_mode='per_layer' training candidate:
                            # loop 0 chooses one Top-2 set, loops 1/2 reuse those IDs.
                            if rep == 0:
                                pair = picked_pair(nonce, pool)
                                previous[layer] = pair
                            else:
                                pair = previous[layer]
                        else:  # token_hash: corpus-conditioned deterministic PROXY
                            t0 = sequence[pos - 1] if pos else 8192
                            t1 = sequence[pos - 2] if pos > 1 else 8192
                            grams = (int(token) << 32) ^ (int(t0) << 16) ^ int(t1)
                            pair = picked_pair(mix64(seed ^ grams ^ (step << 43)), pool)
                        events.extend(((layer, pair[0]), (layer, pair[1])))
            streams.append(events)
    return streams


class ExpertLRU:
    """Physical residency; no alias between step-specific routers and layer weights."""
    def __init__(self, slots: int):
        if slots < 0:
            raise ValueError("negative cache slots")
        self.slots = slots
        self.slots_lru: OrderedDict[tuple[int, int], None] = OrderedDict()

    def touch(self, key: tuple[int, int]) -> bool:
        if key in self.slots_lru:
            self.slots_lru.move_to_end(key)
            return True
        if self.slots:
            self.slots_lru[key] = None
            if len(self.slots_lru) > self.slots:
                self.slots_lru.popitem(last=False)
        return False

    def reset(self):
        self.slots_lru.clear()


def quantile(values: list[int], percentile: int) -> int:
    if not values:
        raise ValueError("empty latency events")
    return sorted(values)[(len(values) * percentile + 99) // 100 - 1]


def replay_expert_cache(
    events: list[list[tuple[int, int]]], *,
    experts_per_layer: int,
    physical_layers: int,
    rdram_slots: int,
    cart_slots: int,
    expert_bytes: int,
    reset_every_tokens: int = 1024,
    all_cart_preloaded: bool = False,
    pinned_keys: tuple[tuple[int, int], ...] = (),
) -> dict:
    if expert_bytes < 1 or not events or cart_slots < 1:
        raise ValueError("invalid replay geometry")
    total_experts = physical_layers * experts_per_layer
    if cart_slots > total_experts:
        raise ValueError("cartridge exceeds unique expert pool")
    if len(pinned_keys) > rdram_slots or len(set(pinned_keys)) != len(pinned_keys):
        raise ValueError("pinned experts exceed unique reserved resident slots")
    for layer, expert in pinned_keys:
        if not 0 <= layer < physical_layers or not 0 <= expert < experts_per_layer:
            raise ValueError("invalid pinned expert")
    pinned = set(pinned_keys)
    cart = ExpertLRU(cart_slots)
    rdram = ExpertLRU(rdram_slots - len(pinned))
    if all_cart_preloaded and cart_slots != total_experts:
        raise ValueError("full preloading requires room for the whole expert bank")
    cart_warmup_bytes = total_experts * expert_bytes if all_cart_preloaded else 0
    if all_cart_preloaded:
        for layer in range(physical_layers):
            for e in range(experts_per_layer):
                cart.touch((layer, e))
    misses = []
    sd_misses = []
    rdram_hits = 0
    cart_hits = 0
    all_requests = 0
    distinct = set()
    for position, token in enumerate(events):
        if reset_every_tokens > 0 and position > 0 and position % reset_every_tokens == 0:
            rdram.reset()
            if not all_cart_preloaded:
                cart.reset()
        physical_misses = 0
        external_misses = 0
        for key in token:
            layer, expert = key
            if not 0 <= layer < physical_layers or not 0 <= expert < experts_per_layer:
                raise ValueError("expert request outside allocated model bank")
            distinct.add(key)
            all_requests += 1
            if key in pinned or rdram.touch(key):
                rdram_hits += 1
                continue
            physical_misses += 1
            if cart.touch(key):
                cart_hits += 1
            else:
                external_misses += 1
        misses.append(physical_misses)
        sd_misses.append(external_misses)
    n = len(events)
    assert rdram_hits + sum(misses) == all_requests
    assert cart_hits + sum(sd_misses) == sum(misses)
    return {
        "rdram_cache_experts": rdram_slots,
        "rdram_pinned_experts": len(pinned),
        "cache_mode": "pinned_per_layer" if pinned else "global_lru",
        "pinned_expert_ids": [list(x) for x in sorted(pinned)],
        "startup_pin_prefetch_pi_bytes": len(pinned) * expert_bytes,
        "startup_pin_prefetch_sd_bytes_if_not_cart_loaded": (
            0 if all_cart_preloaded else len(pinned) * expert_bytes),
        "cart_cache_experts": cart_slots,
        "cache_rdram_bytes_nominal": rdram_slots * (expert_bytes + SAFETY_METADATA_PER_EXPERT),
        "cache_cart_bytes_nominal": cart_slots * expert_bytes,
        "all_cart_preloaded": all_cart_preloaded,
        "startup_cart_prefetch_bytes": cart_warmup_bytes,
        "token_steps": n,
        "expert_requests": all_requests,
        "distinct_layer_experts_requested": len(distinct),
        "rdram_expert_hits": rdram_hits,
        "rdram_hit_ratio": rdram_hits / all_requests,
        "cart_hits_after_rdram_miss": cart_hits,
        "sd_expert_misses": sum(sd_misses),
        "pi_expert_fetches": sum(misses),
        "mean_pi_expert_fetches": sum(misses) / n,
        "p50_pi_expert_fetches": quantile(misses, 50),
        "p95_pi_expert_fetches": quantile(misses, 95),
        "p99_pi_expert_fetches": quantile(misses, 99),
        "max_pi_expert_fetches": max(misses),
        "mean_sd_expert_fetches": sum(sd_misses) / n,
        "p95_sd_expert_fetches": quantile(sd_misses, 95),
        "p99_sd_expert_fetches": quantile(sd_misses, 99),
        "max_sd_expert_fetches": max(sd_misses),
        "expert_pi_bytes_per_token": sum(misses) * expert_bytes / n,
        "sd_paging_bytes_per_token": sum(sd_misses) * expert_bytes / n,
        "sd_miss_byte_p99_per_token": quantile(sd_misses, 99) * expert_bytes,
    }


def bandwidth_only_bounds(row: dict, *, head_bytes: int, expert_bytes: int) -> dict:
    """Physical PI frontier + *hypothetical* SD rate. Not observed latency."""
    pi = PHYSICAL_PI_FRONTIER_BYTES_PER_SECOND
    mean_bytes = head_bytes + row["mean_pi_expert_fetches"] * expert_bytes
    p99_bytes = head_bytes + row["p99_pi_expert_fetches"] * expert_bytes
    sd_mean = row["mean_sd_expert_fetches"] * expert_bytes
    sd_p99 = row["p99_sd_expert_fetches"] * expert_bytes
    return {
        "mean_pi_only_floor_ms": 1000.0 * mean_bytes / pi,
        "p99_pi_only_floor_ms": 1000.0 * p99_bytes / pi,
        "mean_pi_only_upper_tok_s": pi / mean_bytes,
        "sd_hypothetical_only_ms_by_MBps": {
            str(rate): {
                "mean_ms": 1000 * sd_mean / (rate * 1e6),
                "p99_ms": 1000 * sd_p99 / (rate * 1e6),
            } for rate in SD_HYPOTHETICAL_MBPS
        },
        "mean_pi_only_headroom_ms_by_target": {
            str(rate): 1000 / rate - 1000 * mean_bytes / pi
            for rate in (1.0, 1.5, 2.0)
        },
        "p99_pi_only_headroom_ms_by_target": {
            str(rate): 1000 / rate - 1000 * p99_bytes / pi
            for rate in (1.0, 1.5, 2.0)
        },
    }


def compare_frontier(streams: dict[str, list[tuple[int, ...]]]) -> dict:
    cfg = T64CSConfig(kv_share_loops=True)
    if cfg.route_mode != "per_step":
        raise ValueError("replay assumes real model geometry remains per_step")
    f = footprint_report(cfg)
    expert_bytes = f["pi_stream"]["expert_slab_bytes"]
    base = ledger(candidates()["shared_2kv_top2"])
    # Charge current Engram 128 KiB Bloom + 128 KiB sector cache.
    after_engram = base["remaining_after_proxies_bytes"] - 2 * 128 * 1024
    full_bank = cfg.n_physical_layers * cfg.n_groups * cfg.num_experts
    cap_cache = max(CACHE_SLOTS)
    if cap_cache * (expert_bytes + SAFETY_METADATA_PER_EXPERT) > after_engram:
        raise ValueError("expert cache violates analytical RDRAM margin")
    domain_results = {}
    selected = [("rom_fully_loaded", full_bank, True)]
    selected += [(f"sd_cart_{slots}", slots, False) for slots in CART_SLOTS]
    for name, sequences in sorted(streams.items()):
        scenarios = {}
        for scenario in SCENARIOS:
            events = expert_route_events(sequences, scenario=scenario, cfg=cfg)
            profiles = {}
            for profile, cart_cap, all_cart in selected:
                per_cache = {}
                for rslots in CACHE_SLOTS:
                    per_cache[str(rslots)] = replay_expert_cache(
                        events, experts_per_layer=cfg.num_experts,
                        physical_layers=cfg.n_groups * cfg.n_physical_layers,
                        rdram_slots=rslots, cart_slots=cart_cap,
                        expert_bytes=expert_bytes,
                        reset_every_tokens=len(sequences[0]),
                        all_cart_preloaded=all_cart)
                for row in per_cache.values():
                    row["bandwidth_bounds"] = bandwidth_only_bounds(
                        row, head_bytes=f["pi_stream"]["head_bytes_per_token"],
                        expert_bytes=expert_bytes)
                profiles[profile] = per_cache
            pinned_profiles = {}
            # Four static experts, one in each physical layer. The fifth
            # slot remains opportunistic LRU. This is NOT a learned policy.
            pins = tuple((layer, 0) for layer in range(
                cfg.n_groups * cfg.n_physical_layers))
            for profile, cart_cap, all_cart in selected:
                for total_slots in (4, 5):
                    pinned_profiles[f"{profile}_pin{total_slots}"] = replay_expert_cache(
                        events, experts_per_layer=cfg.num_experts,
                        physical_layers=cfg.n_groups * cfg.n_physical_layers,
                        rdram_slots=total_slots, cart_slots=cart_cap,
                        expert_bytes=expert_bytes,
                        reset_every_tokens=len(sequences[0]),
                        all_cart_preloaded=all_cart, pinned_keys=pins)
                    row = pinned_profiles[f"{profile}_pin{total_slots}"]
                    row["bandwidth_bounds"] = bandwidth_only_bounds(
                        row, head_bytes=f["pi_stream"]["head_bytes_per_token"],
                        expert_bytes=expert_bytes)
            scenarios[scenario] = {
                "global_lru": profiles, "layer_pinned": pinned_profiles}
        domain_results[name] = scenarios
    head = f["pi_stream"]["head_bytes_per_token"]
    ms_head = head / PHYSICAL_PI_FRONTIER_BYTES_PER_SECOND * 1000
    return {
        "classification": "SYNTHETIC_ROUTING_OVER_REAL_TOKEN_CONTEXTS_NO_TRAINED_MOE_NO_SD_MEASUREMENT",
        "configuration": {
            "physical_layers": cfg.n_physical_layers,
            "recurrent_passes": cfg.loops,
            "experts_per_layer": cfg.num_experts,
            "top_k": cfg.top_k,
            "per_expert_packed_bytes_estimated": expert_bytes,
            "full_expert_pool_bytes": full_bank * expert_bytes,
            "head_pi_bytes_per_token": head,
            "analytical_rdram_bytes_after_engram_256KiB": after_engram,
            "rdram_cache_slots_tested": list(CACHE_SLOTS),
            "cart_expert_slots_tested": list(CART_SLOTS),
        },
        "physical_pi_frontier_MBps_existing_primitive": PHYSICAL_PI_FRONTIER_BYTES_PER_SECOND / 1e6,
        "expert_router_provenance": "DETERMINISTIC_STRESS_SYNTHETIC_NOT_TRAINED",
        "rdram_cache_excludes_staging_double_buffers": True,
        "cart_total_estimated_bytes_with_entire_expert_pool": f["cart_sdram_bytes"],
        "pi_head_floor_ms_per_token": ms_head,
        "no_expert_miss_upper_bound_tok_s": 1000 / ms_head,
        "target_ms_per_token": {str(rate): 1000 / rate for rate in (1., 1.5, 2.)},
        "hypothetical_sd_sequential_MBps_not_measured": list(SD_HYPOTHETICAL_MBPS),
        "results": domain_results,
        "qualifications": [
            "Router selections synthesized; real MoE checkpoint not yet available",
            "RDRAM cached experts are charged on top of already budgeted double buffers",
            "Full cartridge bank fits modeled SC64 cartridge budget; SD experts not required for this candidate",
            "Cold SD bytes are logical expert payloads; actual command, metadata, alignment, staging and FTL overhead unmeasured",
            "No claim of N64 sustained bandwidth, SD latency, quality or energy",
            "Full model token latency includes CPU/RSP and memory contention missing here",
            "Synthetic per_layer_locked changes router semantics and is a separately trained quality candidate",
            "Cache response to repeated sessions resets every 1024 proxy tokens; real prompt/cache reuse differs",
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--val-windows", type=int, default=4)
    p.add_argument("--tokens-per-window", type=int, default=256)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    from experiments.t64_quality.engram_replay import TOKENIZER_SHA256
    digest = hashlib.sha256((a.data_dir / "tokenizer/tokenizer.json").read_bytes()).hexdigest()
    if digest != TOKENIZER_SHA256:
        raise ValueError("tokenizer drift")
    provenance = {}
    streams = {}
    for domain in ("fineweb", "tinystories", "instruct"):
        sample, detail = sample_token_windows(
            a.data_dir / f"val_{domain}.bin", windows=a.val_windows,
            tokens_per_window=a.tokens_per_window)
        streams[domain] = sample
        provenance[domain] = detail
    out = compare_frontier(streams)
    out["trace_provenance"] = provenance
    out["tokenizer_sha256"] = digest
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    baseline = "rom_fully_loaded"
    result = {}
    for domain, suite in out["results"].items():
        result[domain] = {}
        for scenario, profiles in suite.items():
            x = profiles["global_lru"][baseline]["0"]
            y = profiles["global_lru"][baseline]["5"]
            z = profiles["global_lru"]["sd_cart_32"]["5"]
            pinned = profiles["layer_pinned"]["rom_fully_loaded_pin5"]
            result[domain][scenario] = {
                "rdram5_hit_rate": round(y["rdram_hit_ratio"], 4),
                "rom_pi_fetches_per_token": round(y["mean_pi_expert_fetches"], 3),
                "rom_p99_pi_fetches": y["p99_pi_expert_fetches"],
                "sd_cart32_fetches_per_token": round(z["mean_sd_expert_fetches"], 3),
                "baseline_pi_fetches": round(x["mean_pi_expert_fetches"], 3),
                "pinned_rdram_hit_rate": round(pinned["rdram_hit_ratio"], 4),
                "pinned_mean_pi_fetches": round(pinned["mean_pi_expert_fetches"], 3),
            }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
