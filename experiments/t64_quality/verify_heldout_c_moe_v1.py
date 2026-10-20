#!/usr/bin/env python3
"""Strict offline verifier for the held-out C X3/X4 MoE ROM capture."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scripts.verify_grouped_stream_physical import attributes, read_crc_checked_payload

RDRAM_LIMIT = 7_597_480
CART_LIMIT = 0x3FE0000
CASES = ("ctrl_resident", "x3_moe8", "x4_moe32", "x3_moe8_sd8")
# Must equal e_stage_names of the staged pre-Engram SOL5 core (15 stages; it has no "engram" stage).
STAGES = ("embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore", "aquant", "akey",
          "asoft", "aval", "afin", "act", "head", "argmax")
CASE_ID = {name: i for i, name in enumerate(CASES)}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _one(rows: list[dict[str, str]], case: str, rep: int, prompt: int) -> dict[str, str]:
    found = [r for r in rows if r.get("case") == case and int(r.get("rep", "-1")) == rep
             and int(r.get("prompt", "-1")) == prompt]
    if len(found) != 1:
        raise ValueError(f"expected one {case} rep={rep} prompt={prompt} record, got {len(found)}")
    return found[0]


def _read_build(build: Path) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    manifest_path = build / "manifest.json"
    expected_path = build / "expected.json"
    rom_path = build / "heldout_c_moe_v1.z64"
    elf_path = build / "heldout_c_moe_v1.elf"
    meta = json.loads(manifest_path.read_text())
    expected = json.loads(expected_path.read_text())
    if meta.get("schema") != "tensor64-heldout-c-moe-build-v1":
        raise ValueError("unexpected held-out C build schema")
    for path, key in ((rom_path, "rom_sha256"), (elf_path, "elf_sha256"), (expected_path, "expected_sha256")):
        if not path.is_file() or _sha(path) != meta.get(key):
            raise ValueError(f"build digest mismatch: {path.name}")
    rom = rom_path.read_bytes()
    if len(rom) != meta.get("rom_bytes") or rom[:4] != bytes.fromhex("801f0705") or rom[0x3B:0x3E] != b"NZL":
        raise ValueError("ROM size/header mismatch")
    build_id = meta.get("rom_build_id", "")
    if not build_id.startswith("t64rom1:heldC") or rom.count(build_id.encode()) != 1:
        raise ValueError("ROM build identity missing or duplicated")
    if meta.get("physical_upload_performed") is not False or meta.get("physical_measurement_taken") is not False:
        raise ValueError("build manifest makes unsupported physical claims")
    if expected.get("schema") != "tensor64-heldout-c-moe-host-oracle-v1":
        raise ValueError("host oracle schema mismatch")
    return meta, expected, rom


def validate_build(build: Path) -> dict[str, Any]:
    """Validate only build artifacts; this function has no device side effects."""
    build = Path(build)
    meta, expected, rom = _read_build(build)
    if (int(meta.get("context_length", 0)) != 128 or int(meta.get("prompt_tokens", 0)) != 126
            or int(meta.get("generated_tokens", 0)) != 3
            or meta.get("case_order") != list(CASES)):
        raise ValueError("ROM context or interleaved case contract mismatch")
    if (expected.get("context_length") != 128 or expected.get("prompt_tokens") != 126
            or expected.get("generated_tokens") != 3):
        raise ValueError("host oracle context differs from ROM")
    plan_path = build / "heldout_c_moe_plan_v1.json"
    builder_path = build / "builder.py"
    if not plan_path.is_file() or _sha(plan_path) != meta.get("capacity_plan_sha256"):
        raise ValueError("capacity plan digest mismatch")
    if not builder_path.is_file() or _sha(builder_path) != meta.get("source_sha256", {}).get("builder"):
        raise ValueError("builder source digest mismatch")
    source_hashes = meta.get("source_sha256", {})
    fingerprint = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    if fingerprint != meta.get("source_fingerprint") or build_id_of(meta) != "t64rom1:heldC" + fingerprint[:20]:
        raise ValueError("source fingerprint/build identity mismatch")
    # Bind copied task sources and generated assets to the source manifest.
    for rel, digest in source_hashes.items():
        if rel in ("builder", "capacity_plan", "heldout_expected.h"):
            continue
        if rel == "expected.json":
            path = build / rel
        elif rel in meta.get("assets", {}):
            path = build / rel
        else:
            path = build / "source" / rel
        if not path.is_file() or _sha(path) != digest:
            raise ValueError(f"source provenance digest mismatch: {rel}")
    if source_hashes.get("heldout_expected.h") != source_hashes.get(
            "benchmarks/n64/e2e_decoder_v1/heldout_expected.h"):
        raise ValueError("compiled host-oracle header digest mismatch")
    plan = json.loads(plan_path.read_text())
    if not isinstance(plan, list) or len(plan) != 4 or [x.get("id", "").removeprefix("C_") for x in plan] != list(CASES):
        raise ValueError("capacity plan case list/order mismatch")
    expected_config = (
        (512, 8, 2, 3, 4, 1024, False, 0, 0, 0, 1),
        (512, 8, 2, 3, 4, 512, True, 8, 512, 1, 1),
        (512, 8, 2, 3, 4, 512, True, 32, 512, 1, 1),
        (512, 8, 2, 3, 4, 512, True, 8, 512, 1, 1),
    )
    for name, item, spec in zip(CASES, plan, expected_config):
        c = item.get("config", {})
        got = (c.get("d_model"), c.get("n_heads"), c.get("n_kv_heads"), c.get("n_physical_layers"),
               c.get("loops"), c.get("shared_ffn_hidden"), c.get("use_moe"), c.get("num_experts"),
               c.get("expert_ffn_hidden"), c.get("top_k"), int(c.get("core_resident", False)))
        if got != spec:
            raise ValueError(f"capacity plan geometry mismatch for {name}: {got}")
        ext = item.get("extensions", {})
        if (ext.get("context_tokens") != 128 or ext.get("prompt_tokens") != 126
                or ext.get("generated_tokens") != 3
                or ext.get("expert_fetch_bytes_per_token") != (0 if name == CASES[0] else 1_253_376)
                or ext.get("sd_random_reads_per_token") != (8 if name == CASES[3] else 0)):
            raise ValueError(f"capacity plan execution extension mismatch for {name}")
    if int(meta.get("expert_bank_count", 0)) != 96 or int(meta.get("expert_bank_bytes", 0)) != 417_792:
        raise ValueError("expert bank pool dimensions mismatch")
    assets = meta.get("assets", {})
    expected_assets = {f"l{l}_e{e:02d}.bin" for l in range(3) for e in range(32)}
    if not expected_assets.issubset(assets):
        raise ValueError("one or more expert bank assets are missing")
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
    _reps, prompt_count = _counts(meta)
    rows = expected.get("results")
    if rows is None or len(rows) != 4 * prompt_count * 3 or any(int(r["prompt"]) >= prompt_count for r in rows):
        raise ValueError("host oracle row count mismatch")
    rdram = meta.get("rdram_layout", {})
    if int(rdram.get("limit_bytes", 0)) != RDRAM_LIMIT or rdram.get("expert_slots") != "3 x 417,792 B, one per layer":
        raise ValueError("RDRAM slot geometry mismatch")
    return {"schema": "heldout-c-moe-build-validation-v1", "status": "valid_build_only",
            "rom_sha256": meta["rom_sha256"], "rom_bytes": len(rom), "rom_build_id": meta["rom_build_id"],
            "cart_limit_bytes": CART_LIMIT, "expert_bank_count": 96,
            "expert_bank_bytes": 417_792, "oracle_rows": len(expected["results"]),
            "repetitions_per_case": _reps, "prompt_count": prompt_count}


def _counts(meta: dict[str, Any]) -> tuple[int, int]:
    reps, prompts = meta.get("repetitions_per_case"), meta.get("prompt_count")
    if not isinstance(reps, int) or isinstance(reps, bool) or not 1 <= reps <= 3:
        raise ValueError("manifest repetitions_per_case missing or out of range")
    if not isinstance(prompts, int) or isinstance(prompts, bool) or not 1 <= prompts <= 5:
        raise ValueError("manifest prompt_count missing or out of range")
    return reps, prompts


def build_id_of(meta: dict[str, Any]) -> str:
    return str(meta.get("rom_build_id", ""))


def _prompt_sequences(build: Path) -> list[list[int]]:
    raw = (build / "prompts.bin").read_bytes()
    if raw[:8] != b"T64PRM01" or len(raw) < 16:
        raise ValueError("prompt asset header missing")
    count, gen = int.from_bytes(raw[8:12], "big"), int.from_bytes(raw[12:16], "big")
    if gen != 3:
        raise ValueError("prompt asset generated-token count mismatch")
    out: list[list[int]] = []
    off = 16
    for _ in range(count):
        if off + 4 > len(raw):
            raise ValueError("truncated prompt asset")
        n = int.from_bytes(raw[off:off + 4], "big")
        off += 4
        if n != 126 or off + 2 * n > len(raw):
            raise ValueError("unexpected prompt length")
        out.append([int.from_bytes(raw[off + 2*i:off + 2*i + 2], "big") for i in range(n)])
        off += (2 * n + 3) & ~3
    if off != len(raw):
        raise ValueError("prompt asset has trailing or unparsed bytes")
    return out


def verify(build: Path, sram: Path) -> dict[str, Any]:
    build = Path(build)
    build_report = validate_build(build)
    meta, expected, _rom = _read_build(build)
    raw_text, envelope = read_crc_checked_payload(Path(sram).read_bytes())
    lines = raw_text.splitlines()
    if lines.count("META,schema=heldout_c_moe_v1") != 1:
        raise ValueError("guest telemetry schema missing")
    if lines.count("META,rom_build_id=" + meta["rom_build_id"]) != 1:
        raise ValueError("guest/ROM build identity mismatch")
    if lines.count("STATUS,heldout_c_moe,passed") != 1 or lines.count("T64BENCH,HELDOUT_MOE_DONE,guard=1,sd_case=1") != 1:
        raise ValueError("guest completion or guard record missing")
    if any(line.startswith(("ERROR,", "T64BENCH,CRASH,")) or line == "STATUS,heldout_c_moe,failed" for line in lines):
        raise ValueError("guest error or crash record present")
    pi_rows = [attributes(line, "T64BENCH,PI_DOM1,") for line in lines if line.startswith("T64BENCH,PI_DOM1,")]
    want_pi = {"lat": "5", "pwd": "5", "pgs": "15", "rls": "1"}
    if len(pi_rows) != 1 or any(pi_rows[0].get(k) != v for k, v in want_pi.items()):
        raise ValueError("DOM1 register write/readback missing or incorrect")
    geom = [attributes(line, "T64BENCH,HELDOUT_SD_GEOMETRY,") for line in lines if line.startswith("T64BENCH,HELDOUT_SD_GEOMETRY,")]
    if len(geom) != 1 or geom[0].get("read_only") != "1" or int(geom[0].get("lba_min", "-1")) != 8192 or int(geom[0].get("lba_max", "-1")) != 524288:
        raise ValueError("SD read-only geometry guard missing")
    if int(geom[0].get("partition_first", "-1")) > 8192 or int(geom[0].get("partition_last", "-1")) < 524544:
        raise ValueError("SD geometry does not cover probe read range")
    hz_rows = [attributes(line, "T64BENCH,START,") for line in lines if line.startswith("T64BENCH,START,")]
    if len(hz_rows) != 1 or int(hz_rows[0].get("rdram_bytes", "0")) != 8_388_608:
        raise ValueError("N64 memory/tick-frequency header missing")
    hz = int(hz_rows[0].get("ticks_per_sec", "0"))
    if not 45_000_000 <= hz <= 50_000_000 or envelope["ticks_per_second"] != hz:
        raise ValueError("invalid or inconsistent Count clock")

    reps, prompt_count = _counts(meta)
    oracle_lines = [line for line in lines if line.startswith("T64BENCH,HM_ORACLE,")]
    summary_rows = [attributes(line, "T64BENCH,HELDOUT_MOE_SUMMARY,") for line in lines if line.startswith("T64BENCH,HELDOUT_MOE_SUMMARY,")]
    required_rows = reps * prompt_count * len(CASES) * 3
    if len(oracle_lines) != required_rows or len(summary_rows) != len(CASES) * reps:
        raise ValueError(f"expected {required_rows} compact output oracle rows and {len(CASES) * reps} per-case summaries "
                         f"({reps} repetitions x {prompt_count} prompts, interleaved)")
    expected_map = {}
    for row in expected["results"]:
        key = (row["case"], int(row["prompt"]), int(row["gen"]))
        if key in expected_map:
            raise ValueError("duplicate host-oracle key")
        expected_map[key] = row
    prompt_ids = _prompt_sequences(build)
    if len(prompt_ids) < prompt_count:
        raise ValueError("prompt asset has fewer prompts than the manifest prompt_count")
    expected_rows = []
    for rep in range(reps):
        for prompt in range(prompt_count):
            for case in CASES:
                for gen in range(3):
                    expected_rows.append((rep, prompt, case, gen))
    oracle_by_case_rep: dict[tuple[str, int], list[list[int]]] = {(case, rep): [] for case in CASES for rep in range(reps)}
    for index, (line, key) in enumerate(zip(oracle_lines, expected_rows)):
        rep, prompt, case, gen = key
        cid = CASE_ID[case]
        fields = line.removeprefix("T64BENCH,HM_ORACLE,").split(",")
        if len(fields) != 12:
            raise ValueError("compact oracle row field count mismatch")
        r, p, c, j, token, ident = map(int, fields[:6])
        vcrc, lcrc = int(fields[6], 16), int(fields[7], 16)
        routes = tuple(map(int, fields[8:11]))
        reuse = int(fields[11])
        if (r, p, c, j) != (rep, prompt, cid, gen):
            raise ValueError("oracle rows are not in interleaved rep/prompt/case order")
        exp = expected_map[(case, prompt, gen)]
        input_token = prompt_ids[prompt][-1] if gen == 0 else int(expected_map[(case, prompt, gen - 1)]["id"])
        if (token != input_token or ident != int(exp["id"])
                or vcrc != int(exp["vector_crc"], 16) or lcrc != int(exp["logit_crc"], 16)):
            raise ValueError(f"host oracle mismatch for {case} rep={rep} prompt={prompt} gen={gen}")
        moe = case != "ctrl_resident"
        expert_count = 32 if case == "x4_moe32" else 8
        if (any(x < 0 or x >= expert_count for x in routes) if moe else routes != (0, 0, 0)):
            raise ValueError("router pick outside case expert range")
        if not 0 <= reuse <= 3:
            raise ValueError("reuse-potential count outside [0,3]")
        oracle_by_case_rep[(case, rep)].append([prompt, gen, ident, vcrc, lcrc, *routes, reuse])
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
        for rep in range(reps):
            row = summary_map.get((case, rep))
            if not row:
                raise ValueError(f"missing {case} repetition {rep} summary")
            tokens = int(row.get("tokens", "0"))
            total_ticks = int(row.get("total_ticks", "0"))
            if tokens != prompt_count * 3 or total_ticks <= 0:
                raise ValueError("case/repetition token count or total time invalid")
            ms = float(row["ms_per_token"])
            if not math.isclose(ms, total_ticks * 1000.0 / (tokens * hz), rel_tol=0.0, abs_tol=0.00002):
                raise ValueError("case mean milliseconds do not match accumulated Count ticks")
            stage_ticks = {name: int(row.get(name, "-1")) for name in STAGES}
            if min(stage_ticks.values()) < 0 or sum(stage_ticks.values()) > total_ticks:
                raise ValueError("aggregate stage ticks are incomplete or exceed end-to-end ticks")
            moe = case != "ctrl_resident"
            fetches, pi_bytes, pi_ticks = int(row["expert_fetches"]), int(row["pi_bytes"]), int(row["pi_ticks"])
            if (fetches, pi_bytes) != ((tokens * 3, tokens * 1_253_376) if moe else (0, 0)):
                raise ValueError("always-fetch expert PI totals mismatch")
            router_ticks, wait_ticks = int(row["router_ticks"]), int(row["pi_wait_ticks"])
            if (router_ticks <= 0 if moe else router_ticks != 0) or wait_ticks < 0 or (pi_ticks <= 0 if moe else pi_ticks != 0):
                raise ValueError("CPU router or PI issue/fence/wait timing missing")
            pi_mbs = float(row["pi_mb_s"])
            expected_mbs = pi_bytes * hz / (pi_ticks * 1_000_000.0) if pi_ticks else 0.0
            if not math.isclose(pi_mbs, expected_mbs, rel_tol=0.001, abs_tol=0.001):
                raise ValueError("effective PI MB/s does not match issue-to-fence window")
            sd_reads, sd_ticks = int(row["sd_reads"]), int(row["sd_ticks"])
            if sd_reads != (tokens * 8 if case == CASES[3] else 0) or (case == CASES[3] and sd_ticks <= 0):
                raise ValueError("SD reads/token or timing mismatch")
            sd_checksum = row.get("sd_checksum", "")
            if len(sd_checksum) != 8 or any(ch not in "0123456789abcdefABCDEF" for ch in sd_checksum):
                raise ValueError("aggregate SD checksum missing")
            reuse = int(row["reuse_saved"])
            if not 0 <= reuse <= 3 * tokens:
                raise ValueError("reuse-potential total outside [0, 3 tokens]")
            detailed = {name: int(row.get(name, "-1")) for name in detailed_names}
            if min(detailed.values()) < 0 or (moe and detailed["expert_gemv"] <= 0):
                raise ValueError("shared/expert per-pass stage totals missing")
            high = int(row.get("rdram_highwater_bytes", "0"))
            if high <= 0 or high > RDRAM_LIMIT:
                raise ValueError(f"RDRAM high-water exceeds safety limit: {high}")
            token_records = oracle_by_case_rep[(case, rep)]
            if len(token_records) != tokens:
                raise ValueError("token oracle count differs from aggregate summary")
            report_cases[case].append({"rep": rep, "decoded_tokens": tokens, "ms_per_decoded_token": ms,
                "total_ticks": total_ticks, "stage_ticks_total": stage_ticks,
                "stage_ticks_per_decoded_token": {k: v / tokens for k, v in stage_ticks.items()},
                "stage_sum_ticks": sum(stage_ticks.values()), "unattributed_ticks": total_ticks - sum(stage_ticks.values()),
                "router_ticks_total": router_ticks, "router_picks_by_prompt_and_gen": token_records,
                "reuse_policy_fetches_saved": reuse, "expert_fetches": fetches,
                "pi_bytes_total": pi_bytes, "pi_bytes_per_token": pi_bytes // tokens,
                "pi_effective_issue_to_fence_MB_s": pi_mbs, "pi_issue_to_fence_ticks_total": pi_ticks,
                "pi_wait_ticks_total": wait_ticks, "pi_wait_ticks_per_token": wait_ticks / tokens,
                "sd_reads_total": sd_reads, "sd_reads_per_token": sd_reads // tokens,
                "sd_ticks_total": sd_ticks, "sd_checksum": sd_checksum.lower(),
                "shared_expert_stage_ticks_total": detailed,
                "shared_expert_stage_ticks_per_ffn_pass": {k: v / (tokens * 12) for k, v in detailed.items()},
                "rdram_highwater_bytes": high})
    final_heap = [attributes(line, "T64BENCH,HELDOUT_HEAP,") for line in lines if line.startswith("T64BENCH,HELDOUT_HEAP,")]
    if len(final_heap) != 1 or int(final_heap[0].get("rdram_accounted_highwater_bytes", "0")) > RDRAM_LIMIT:
        raise ValueError("final aggregate RDRAM high-water missing or over budget")
    final_high = int(final_heap[0]["rdram_accounted_highwater_bytes"])
    if final_high < max(int(x["rdram_highwater_bytes"]) for rows in report_cases.values() for x in rows):
        raise ValueError("aggregate RDRAM high-water is below a case/repetition high-water")
    return {"schema": "heldout-c-moe-physical-capture-v1", "status": "accepted_bit_exact",
        "repetitions_per_case": reps, "prompt_count": prompt_count,
        "evidence_class": "physical-console capture; build validation and host tests alone are not physical performance evidence",
        "rom_sha256": meta["rom_sha256"], "rom_build_id": meta["rom_build_id"], "context_length": 128,
        "prompt_tokens": 126, "generated_tokens": 3, "ticks_per_second": hz,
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
