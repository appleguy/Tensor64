#!/usr/bin/env python3
"""Strict offline verifier for the held-out MoE v3 ROM capture (top-2 small experts, wide expert, cheap cache maintenance)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scripts.verify_grouped_stream_physical import attributes, read_crc_checked_payload

NAME = "heldout_moe_v3"
RDRAM_LIMIT = 7_597_480
CART_LIMIT = 0x3FE0000
CASES = ("ctrl_resident", "t2_moe8", "t2_moe8_cr", "x3w_moe8")
CASE_ID = {name: i for i, name in enumerate(CASES)}
# Must equal e_stage_names of the staged pre-Engram SOL5 core (15 stages; it has no "engram" stage).
STAGES = ("embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore", "aquant", "akey",
          "asoft", "aval", "afin", "act", "head", "argmax")
BANK_BYTES = {"t2_": 208_896, "w_": 626_688}
CASE_SPEC = {
    "ctrl_resident": {"shared_ffn": 1024, "top_k": 0, "expert_ffn": 0, "slots_per_layer": 0, "bank_bytes": 0, "cheap_cache": False},
    "t2_moe8": {"shared_ffn": 512, "top_k": 2, "expert_ffn": 256, "slots_per_layer": 2, "bank_bytes": 208_896, "cheap_cache": False},
    "t2_moe8_cr": {"shared_ffn": 512, "top_k": 2, "expert_ffn": 256, "slots_per_layer": 2, "bank_bytes": 208_896, "cheap_cache": True},
    "x3w_moe8": {"shared_ffn": 256, "top_k": 1, "expert_ffn": 768, "slots_per_layer": 1, "bank_bytes": 626_688, "cheap_cache": False},
}
ORACLE_FIELDS = 15
TOKEN_FIELDS = 12


CHEAP_CLOCK_TICKS_PER_FETCH = 1024  # clock-read overhead allowance per fence for the NULL cache hooks (console max 143 ticks = 3 us, s3; one real slot pass ~5e4)

def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read_build(build: Path) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    manifest_path, expected_path = build / "manifest.json", build / "expected.json"
    rom_path, elf_path = build / f"{NAME}.z64", build / f"{NAME}.elf"
    meta = json.loads(manifest_path.read_text())
    expected = json.loads(expected_path.read_text())
    if meta.get("schema") != "tensor64-heldout-moe-v3-build-v1":
        raise ValueError("unexpected held-out MoE v3 build schema")
    for path, key in ((rom_path, "rom_sha256"), (elf_path, "elf_sha256"), (expected_path, "expected_sha256")):
        if not path.is_file() or _sha(path) != meta.get(key):
            raise ValueError(f"build digest mismatch: {path.name}")
    rom = rom_path.read_bytes()
    if len(rom) != meta.get("rom_bytes") or rom[:4] != bytes.fromhex("801f0705") or rom[0x3B:0x3E] != b"NZL":
        raise ValueError("ROM size/header mismatch")
    build_id = meta.get("rom_build_id", "")
    if not build_id.startswith("t64rom1:heldM3") or rom.count(build_id.encode()) != 1:
        raise ValueError("ROM build identity missing or duplicated")
    if meta.get("physical_upload_performed") is not False or meta.get("physical_measurement_taken") is not False:
        raise ValueError("build manifest makes unsupported physical claims")
    if expected.get("schema") != "tensor64-heldout-moe-v3-host-oracle-v1":
        raise ValueError("host oracle schema mismatch")
    return meta, expected, rom


def _counts(meta: dict[str, Any]) -> tuple[int, int, int]:
    reps, prompts, gen = meta.get("repetitions_per_case"), meta.get("prompt_count"), meta.get("generated_tokens")
    for value, lo, hi, what in ((reps, 1, 3, "repetitions_per_case"), (prompts, 1, 5, "prompt_count"), (gen, 1, 16, "generated_tokens")):
        if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
            raise ValueError(f"manifest {what} missing or out of range")
    return reps, prompts, gen


def validate_build(build: Path) -> dict[str, Any]:
    """Validate only build artifacts; this function has no device side effects."""
    build = Path(build)
    meta, expected, rom = _read_build(build)
    reps, prompt_count, gen = _counts(meta)
    if (int(meta.get("context_length", 0)) != 128 or int(meta.get("prompt_tokens", 0)) != 129 - gen
            or meta.get("case_order") != list(CASES)):
        raise ValueError("ROM context or interleaved case contract mismatch")
    if (expected.get("context_length") != 128 or expected.get("prompt_tokens") != 129 - gen
            or expected.get("generated_tokens") != gen):
        raise ValueError("host oracle context differs from ROM")
    if meta.get("case_spec") != CASE_SPEC:
        raise ValueError("case geometry/slot/cache-maintenance spec mismatch")
    builder_path = build / "builder.py"
    if not builder_path.is_file() or _sha(builder_path) != meta.get("source_sha256", {}).get("builder"):
        raise ValueError("builder source digest mismatch")
    source_hashes = meta.get("source_sha256", {})
    fingerprint = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    if fingerprint != meta.get("source_fingerprint") or meta.get("rom_build_id") != "t64rom1:heldM3" + fingerprint[:20]:
        raise ValueError("source fingerprint/build identity mismatch")
    for rel, digest in source_hashes.items():
        if rel in ("builder", "heldout_expected.h"):
            continue
        if rel == "expected.json" or rel in meta.get("assets", {}):
            path = build / rel
        else:
            path = build / "source" / rel
        if not path.is_file() or _sha(path) != digest:
            raise ValueError(f"source provenance digest mismatch: {rel}")
    if source_hashes.get("heldout_expected.h") != source_hashes.get("benchmarks/n64/e2e_decoder_v1/heldout_expected.h"):
        raise ValueError("compiled host-oracle header digest mismatch")
    if int(meta.get("expert_bank_count", 0)) != 48 or int(meta.get("experts_per_layer", 0)) != 8:
        raise ValueError("expert bank pool dimensions mismatch")
    assets = meta.get("assets", {})
    for prefix, nbytes in BANK_BYTES.items():
        for l in range(3):
            for e in range(8):
                name = f"{prefix}l{l}_e{e:02d}.bin"
                if name not in assets or int(assets[name]["bytes"]) != nbytes:
                    raise ValueError(f"expert bank asset missing or wrong size: {name}")
    for name in ("weights1024.bin", "weights512.bin", "weights256.bin", "prompts.bin", "router.bin"):
        if name not in assets:
            raise ValueError(f"asset missing: {name}")
    if int(assets["router.bin"]["bytes"]) != 3 * 8 * 512:
        raise ValueError("router asset size mismatch")
    layout = meta.get("cart_sdram_layout", {})
    if int(layout.get("cart_limit_bytes", -1)) != CART_LIMIT:
        raise ValueError("cart SDRAM limit missing or incorrect")
    if not (0 < int(meta["rom_bytes"]) < CART_LIMIT):
        raise ValueError("ROM image does not fit cart SDRAM")
    if layout.get("rom_image") != [0, int(meta["rom_bytes"])] or layout.get("free_cart_sdram") != [int(meta["rom_bytes"]), CART_LIMIT]:
        raise ValueError("ROM/free SDRAM ranges mismatch")
    dfs_assets = layout.get("dfs_assets", {})
    if set(dfs_assets) != set(assets):
        raise ValueError("cart range map does not cover every DFS asset")
    for name, ent in assets.items():
        ran = dfs_assets[name]
        if (int(ran.get("bytes", -1)) != int(ent["bytes"]) or int(ran.get("end", -1)) - int(ran.get("start", -1)) != int(ent["bytes"])
                or int(ran["end"]) > len(rom) or ran.get("sha256") != ent.get("sha256")
                or _sha(build / name) != ent.get("sha256")):
            raise ValueError(f"cart asset range/hash mismatch: {name}")
    rows = expected.get("results")
    if rows is None or len(rows) != 4 * prompt_count * gen or any(int(r["prompt"]) >= prompt_count for r in rows):
        raise ValueError("host oracle row count mismatch")
    if int(meta.get("rdram_layout", {}).get("limit_bytes", 0)) != RDRAM_LIMIT:
        raise ValueError("RDRAM limit mismatch")
    if not meta.get("icache_alias") or meta["icache_alias"].get("any_overlap") is not False:
        raise ValueError("I-cache attention/lrintf alias check missing or failing")
    return {"schema": "heldout-moe-v3-build-validation-v1", "status": "valid_build_only",
            "rom_sha256": meta["rom_sha256"], "rom_bytes": len(rom), "rom_build_id": meta["rom_build_id"],
            "cart_limit_bytes": CART_LIMIT, "expert_bank_count": 48, "oracle_rows": len(rows),
            "repetitions_per_case": reps, "prompt_count": prompt_count, "generated_tokens": gen}


def _prompt_sequences(build: Path, gen: int) -> list[list[int]]:
    raw = (build / "prompts.bin").read_bytes()
    if raw[:8] != b"T64PRM01" or len(raw) < 16:
        raise ValueError("prompt asset header missing")
    count, got_gen = int.from_bytes(raw[8:12], "big"), int.from_bytes(raw[12:16], "big")
    if got_gen != gen:
        raise ValueError("prompt asset generated-token count mismatch")
    out: list[list[int]] = []
    off = 16
    for _ in range(count):
        if off + 4 > len(raw):
            raise ValueError("truncated prompt asset")
        n = int.from_bytes(raw[off:off + 4], "big")
        off += 4
        if n != 129 - gen or off + 2 * n > len(raw):
            raise ValueError("unexpected prompt length")
        out.append([int.from_bytes(raw[off + 2 * i:off + 2 * i + 2], "big") for i in range(n)])
        off += (2 * n + 3) & ~3
    if off != len(raw):
        raise ValueError("prompt asset has trailing or unparsed bytes")
    return out


def _mean_block(rows: list[dict[str, int]], hz: int) -> dict[str, Any]:
    if not rows:
        return {"tokens": 0}
    out: dict[str, Any] = {"tokens": len(rows)}
    for key in ("fence", "pi_fence", "pre", "post", "router", "fetches"):
        mean = sum(r[key] for r in rows) / len(rows)
        out[f"{key}_ticks_mean" if key != "fetches" else "fetches_mean"] = mean
        if key != "fetches":
            out[f"{key}_ms_mean"] = mean * 1000.0 / hz
    return out


def verify(build: Path, sram: Path) -> dict[str, Any]:
    build = Path(build)
    build_report = validate_build(build)
    meta, expected, _rom = _read_build(build)
    reps, prompt_count, gen = _counts(meta)
    raw_text, envelope = read_crc_checked_payload(Path(sram).read_bytes())
    lines = raw_text.splitlines()
    if lines.count("META,schema=heldout_moe_v3") != 1:
        raise ValueError("guest telemetry schema missing")
    if lines.count("META,rom_build_id=" + meta["rom_build_id"]) != 1:
        raise ValueError("guest/ROM build identity mismatch")
    if lines.count("STATUS,heldout_moe_v3,passed") != 1 or lines.count("T64BENCH,HELDOUT_MOE_DONE,guard=1,sd_case=0") != 1:
        raise ValueError("guest completion or guard record missing")
    if any(line.startswith(("ERROR,", "T64BENCH,CRASH,")) or line == "STATUS,heldout_moe_v3,failed" for line in lines):
        raise ValueError("guest error or crash record present")
    pi_rows = [attributes(line, "T64BENCH,PI_DOM1,") for line in lines if line.startswith("T64BENCH,PI_DOM1,")]
    want_pi = {"lat": "5", "pwd": "5", "pgs": "15", "rls": "1"}
    if len(pi_rows) != 1 or any(pi_rows[0].get(k) != v for k, v in want_pi.items()):
        raise ValueError("DOM1 register write/readback missing or incorrect")
    geom = [attributes(line, "T64BENCH,HELDOUT_SD_GEOMETRY,") for line in lines if line.startswith("T64BENCH,HELDOUT_SD_GEOMETRY,")]
    if len(geom) != 1 or geom[0].get("read_only") != "1" or int(geom[0].get("lba_min", "-1")) != 8192 or int(geom[0].get("lba_max", "-1")) != 524288:
        raise ValueError("boot SD read-only geometry guard missing")
    if int(geom[0].get("partition_first", "-1")) > 8192 or int(geom[0].get("partition_last", "-1")) < 524544:
        raise ValueError("SD geometry does not cover probe read range")
    hz_rows = [attributes(line, "T64BENCH,START,") for line in lines if line.startswith("T64BENCH,START,")]
    if len(hz_rows) != 1 or int(hz_rows[0].get("rdram_bytes", "0")) != 8_388_608:
        raise ValueError("N64 memory/tick-frequency header missing")
    hz = int(hz_rows[0].get("ticks_per_sec", "0"))
    if not 45_000_000 <= hz <= 50_000_000 or envelope["ticks_per_second"] != hz:
        raise ValueError("invalid or inconsistent Count clock")

    oracle_lines = [line for line in lines if line.startswith("T64BENCH,HM_ORACLE,")]
    token_lines = [line for line in lines if line.startswith("T64BENCH,HM_TOKEN,")]
    summary_rows = [attributes(line, "T64BENCH,HELDOUT_MOE_SUMMARY,") for line in lines if line.startswith("T64BENCH,HELDOUT_MOE_SUMMARY,")]
    required_rows = reps * prompt_count * len(CASES) * gen
    required_tokens = reps * prompt_count * (len(CASES) - 1) * gen
    if len(oracle_lines) != required_rows or len(token_lines) != required_tokens or len(summary_rows) != len(CASES) * reps:
        raise ValueError(f"expected {required_rows} oracle rows, {required_tokens} per-token rows and {len(CASES) * reps} summaries "
                         f"({reps} reps x {prompt_count} prompts x {gen} tokens, interleaved)")
    expected_map = {}
    for row in expected["results"]:
        key = (row["case"], int(row["prompt"]), int(row["gen"]))
        if key in expected_map:
            raise ValueError("duplicate host-oracle key")
        expected_map[key] = row
    prompt_ids = _prompt_sequences(build, gen)
    if len(prompt_ids) < prompt_count:
        raise ValueError("prompt asset has fewer prompts than the manifest prompt_count")
    order = [(rep, prompt, case, g) for rep in range(reps) for prompt in range(prompt_count) for case in CASES for g in range(gen)]
    oracle_by_case_rep: dict[tuple[str, int], list[list[int]]] = {(case, rep): [] for case in CASES for rep in range(reps)}
    for line, (rep, prompt, case, g) in zip(oracle_lines, order):
        fields = line.removeprefix("T64BENCH,HM_ORACLE,").split(",")
        if len(fields) != ORACLE_FIELDS:
            raise ValueError("oracle row field count mismatch")
        r, p, c, j, token, ident = map(int, fields[:6])
        vcrc, lcrc = int(fields[6], 16), int(fields[7], 16)
        routes = list(map(int, fields[8:14]))   # r0 r1 r2 (best expert per layer), s0 s1 s2 (second expert per layer)
        reuse = int(fields[14])
        if (r, p, c, j) != (rep, prompt, CASE_ID[case], g):
            raise ValueError("oracle rows are not in interleaved rep/prompt/case order")
        exp = expected_map[(case, prompt, g)]
        input_token = prompt_ids[prompt][-1] if g == 0 else int(expected_map[(case, prompt, g - 1)]["id"])
        if (token != input_token or ident != int(exp["id"])
                or vcrc != int(exp["vector_crc"], 16) or lcrc != int(exp["logit_crc"], 16)):
            raise ValueError(f"host oracle mismatch for {case} rep={rep} prompt={prompt} gen={g}")
        want_routes = [int(exp[k]) for k in ("r0", "r1", "r2", "s0", "s1", "s2")]
        if routes != want_routes or reuse != int(exp["reuse"]):
            raise ValueError(f"router picks/reuse differ from the host oracle for {case} rep={rep} prompt={prompt} gen={g}")
        spec = CASE_SPEC[case]
        if spec["top_k"] == 2 and any(routes[i] == routes[i + 3] for i in range(3)):
            raise ValueError("top-2 picked the same expert twice")
        if any(x < 0 or x >= 8 for x in routes) or (spec["top_k"] < 2 and routes[3:] != [0, 0, 0]):
            raise ValueError("router pick outside the case expert range")
        if not 0 <= reuse <= 3 * spec["top_k"]:
            raise ValueError("reuse-potential count outside [0, 3*top_k]")
        oracle_by_case_rep[(case, rep)].append([prompt, g, ident, vcrc, lcrc, *routes, reuse])
    # per-token instrumentation (buffered in RAM on the guest, printed after the timed windows)
    token_rows: dict[tuple[str, int], list[dict[str, int]]] = {(case, rep): [] for case in CASES[1:] for rep in range(reps)}
    token_order = [t for t in order if t[2] != "ctrl_resident"]
    for line, (rep, prompt, case, g) in zip(token_lines, token_order):
        fields = line.removeprefix("T64BENCH,HM_TOKEN,").split(",")
        if len(fields) != TOKEN_FIELDS:
            raise ValueError("per-token row field count mismatch")
        r, p, c, j, src, issues, fence, pi_fence, pre, post, router, fetches = map(int, fields)
        if (r, p, c, j) != (rep, prompt, CASE_ID[case], g):
            raise ValueError("per-token rows are not in interleaved rep/prompt/case order")
        spec = CASE_SPEC[case]
        host_src = int(expected_map[(case, prompt, g)]["src"])
        if src != host_src or issues != (1 if g + 1 < gen else 0):
            raise ValueError("per-token source/issue flag mismatch")
        if fetches != issues * 3 * spec["top_k"]:
            raise ValueError(f"per-token fetch count differs from the plan for {case} gen={g}")
        if min(fence, pi_fence, pre, post, router) < 0 or (issues and router <= 0):
            raise ValueError("per-token router timing missing")
        if spec["cheap_cache"]:
            # pre/post timers bracket a NULL hook: only the two clock reads remain (pre ~11, post <=105 ticks per fence on the
            # console, s1 2026-10-19). A real hit-op pass over one slot is ~3e4+ ticks, so this bound still
            # rejects any per-fetch cache op by >100x.
            # fences per token <= fetches issued + the token-start fence
            if pre > CHEAP_CLOCK_TICKS_PER_FETCH * (fetches + 1) or post > CHEAP_CLOCK_TICKS_PER_FETCH * (fetches + 1):
                raise ValueError("cheap-cache case recorded per-fetch cache maintenance")
        elif post <= 0 or (issues and pre <= 0):
            raise ValueError("cache-maintenance ticks missing in a case that performs it")
        token_rows[(case, rep)].append({"prompt": prompt, "gen": g, "src": src, "issues": issues, "fence": fence,
                                        "pi_fence": pi_fence, "pre": pre, "post": post, "router": router, "fetches": fetches})
    summary_map: dict[tuple[str, int], dict[str, str]] = {}
    detailed_names = ("shared_norm", "shared_quant", "shared_gemv", "shared_epilogue", "shared_act",
                      "expert_norm", "expert_quant", "expert_gemv", "expert_epilogue", "expert_act")
    report_cases: dict[str, list[dict[str, Any]]] = {case: [] for case in CASES}
    for row in summary_rows:
        case, rep = row.get("case", ""), int(row.get("rep", "-1"))
        key = (case, rep)
        if case not in CASE_ID or rep not in range(reps) or key in summary_map:
            raise ValueError("unknown or duplicate case/repetition summary")
        summary_map[key] = row
    for case in CASES:
        spec = CASE_SPEC[case]
        for rep in range(reps):
            row = summary_map.get((case, rep))
            if not row:
                raise ValueError(f"missing {case} repetition {rep} summary")
            tokens = int(row.get("tokens", "0"))
            total_ticks = int(row.get("total_ticks", "0"))
            if tokens != prompt_count * gen or total_ticks <= 0:
                raise ValueError("case/repetition token count or total time invalid")
            ms = float(row["ms_per_token"])
            if not math.isclose(ms, total_ticks * 1000.0 / (tokens * hz), rel_tol=0.0, abs_tol=0.00002):
                raise ValueError("case mean milliseconds do not match accumulated Count ticks")
            stage_ticks = {name: int(row.get(name, "-1")) for name in STAGES}
            if min(stage_ticks.values()) < 0 or sum(stage_ticks.values()) > total_ticks:
                raise ValueError("aggregate stage ticks are incomplete or exceed end-to-end ticks")
            moe = case != "ctrl_resident"
            if (int(row.get("top_k", "-1")), int(row.get("slot_bytes", "-1"))) != (spec["top_k"], spec["bank_bytes"]):
                raise ValueError("summary top_k/slot_bytes differ from the case spec")
            fetches, pi_bytes, pi_ticks = int(row["expert_fetches"]), int(row["pi_bytes"]), int(row["pi_ticks"])
            want_fetches = tokens * 3 * spec["top_k"]
            if (fetches, pi_bytes) != (want_fetches, want_fetches * spec["bank_bytes"]):
                raise ValueError("expert PI fetch totals differ from the plan")
            if int(row.get("max_dma_in_flight", "-1")) != (1 if moe else 0):
                raise ValueError("more than one PI DMA in flight (or none recorded)")
            router_ticks, wait_ticks = int(row["router_ticks"]), int(row["pi_wait_ticks"])
            if (router_ticks <= 0 if moe else router_ticks != 0) or wait_ticks < 0 or (pi_ticks <= 0 if moe else pi_ticks != 0):
                raise ValueError("CPU router or PI issue/fence/wait timing missing")
            pi_mbs = float(row["pi_mb_s"])
            expected_mbs = pi_bytes * hz / (pi_ticks * 1_000_000.0) if pi_ticks else 0.0
            if not math.isclose(pi_mbs, expected_mbs, rel_tol=0.001, abs_tol=0.001):
                raise ValueError("effective PI MB/s does not match issue-to-fence window")
            if (int(row["sd_reads"]), int(row["sd_ticks"])) != (0, 0):
                raise ValueError("v3 performs no SD reads in the decode cases")
            reuse = int(row["reuse_saved"])
            if not 0 <= reuse <= 3 * spec["top_k"] * tokens:
                raise ValueError("reuse-potential total outside [0, 3*top_k per token]")
            detailed = {name: int(row.get(name, "-1")) for name in detailed_names}
            if min(detailed.values()) < 0 or (moe and detailed["expert_gemv"] <= 0):
                raise ValueError("shared/expert per-pass stage totals missing")
            high = int(row.get("rdram_highwater_bytes", "0"))
            if high <= 0 or high > RDRAM_LIMIT:
                raise ValueError(f"RDRAM high-water exceeds safety limit: {high}")
            token_records = oracle_by_case_rep[(case, rep)]
            if len(token_records) != tokens:
                raise ValueError("token oracle count differs from aggregate summary")
            entry: dict[str, Any] = {"rep": rep, "decoded_tokens": tokens, "ms_per_decoded_token": ms,
                "total_ticks": total_ticks, "stage_ticks_total": stage_ticks,
                "stage_ticks_per_decoded_token": {k: v / tokens for k, v in stage_ticks.items()},
                "stage_sum_ticks": sum(stage_ticks.values()), "unattributed_ticks": total_ticks - sum(stage_ticks.values()),
                "router_ticks_total": router_ticks, "router_picks_by_prompt_and_gen": token_records,
                "reuse_policy_fetches_saved": reuse, "expert_fetches": fetches,
                "pi_bytes_total": pi_bytes, "pi_bytes_per_token": pi_bytes // tokens,
                "pi_effective_issue_to_fence_MB_s": pi_mbs, "pi_issue_to_fence_ticks_total": pi_ticks,
                "pi_wait_ticks_total": wait_ticks, "pi_wait_ticks_per_token": wait_ticks / tokens,
                "max_dma_in_flight": int(row["max_dma_in_flight"]),
                "shared_expert_stage_ticks_total": detailed,
                "shared_expert_stage_ticks_per_ffn_pass": {k: v / (tokens * 12) for k, v in detailed.items()},
                "rdram_highwater_bytes": high}
            if moe:
                rows = token_rows[(case, rep)]
                if len(rows) != tokens:
                    raise ValueError("per-token instrumentation count differs from aggregate summary")
                for key, sname in (("fence", "fence_ticks"), ("pi_fence", "pi_fence_ticks"), ("pre", "pre_cache_ticks"), ("post", "post_cache_ticks")):
                    if sum(r[key] for r in rows) != int(row[sname]):
                        raise ValueError(f"per-token {key} ticks do not sum to the summary {sname}")
                cap = CHEAP_CLOCK_TICKS_PER_FETCH * sum(r["fetches"] + 1 for r in rows)
                if spec["cheap_cache"] and (int(row["pre_cache_ticks"]) > cap or int(row["post_cache_ticks"]) > cap):
                    raise ValueError("cheap-cache summary records cache maintenance")
                prefetched = [r for r in rows if r["src"] == 0]
                entry.update({"per_token_rows": rows,
                    "per_token_means_all_decoded_tokens": _mean_block(rows, hz),
                    "per_token_means_prefetched_tokens_only": _mean_block(prefetched, hz),
                    "per_token_means_prefetch_issuing_tokens": _mean_block([r for r in rows if r["issues"]], hz)})
            report_cases[case].append(entry)
    final_heap = [attributes(line, "T64BENCH,HELDOUT_HEAP,") for line in lines if line.startswith("T64BENCH,HELDOUT_HEAP,")]
    if len(final_heap) != 1 or int(final_heap[0].get("rdram_accounted_highwater_bytes", "0")) > RDRAM_LIMIT:
        raise ValueError("final aggregate RDRAM high-water missing or over budget")
    final_high = int(final_heap[0]["rdram_accounted_highwater_bytes"])
    if final_high < max(int(x["rdram_highwater_bytes"]) for rows in report_cases.values() for x in rows):
        raise ValueError("aggregate RDRAM high-water is below a case/repetition high-water")
    return {"schema": "heldout-moe-v3-physical-capture-v1", "status": "accepted_bit_exact",
        "repetitions_per_case": reps, "prompt_count": prompt_count,
        "evidence_class": "physical-console capture; build validation and host tests alone are not physical performance evidence",
        "rom_sha256": meta["rom_sha256"], "rom_build_id": meta["rom_build_id"], "context_length": 128,
        "prompt_tokens": 129 - gen, "generated_tokens": gen, "ticks_per_second": hz,
        "rdram_safety_limit_bytes": RDRAM_LIMIT,
        "rdram_highwater_bytes_by_case": {case: max(x["rdram_highwater_bytes"] for x in report_cases[case]) for case in CASES},
        "aggregate_rdram_highwater_bytes": final_high,
        "pi_dom1_registers": want_pi, "sd_geometry": geom[0], "cases": report_cases,
        "sram_envelope": envelope, "build_validation": build_report}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--sram", required=True, type=Path, help="captured telemetry.sav")
    args = ap.parse_args()
    print(json.dumps(verify(args.build, args.sram), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
