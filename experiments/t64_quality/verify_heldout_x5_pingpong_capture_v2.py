"""Strict CRC-bound verifier for the X5 ping-pong held-out ROM capture."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

from scripts.verify_grouped_stream_physical import attributes, read_crc_checked_payload

RDRAM_LIMIT = 7_597_480
CASE_IDS = ("ctrl_resident", "x5_pingpong", "x5_pingpong_sd8")
STAGES = ("embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore", "aquant", "akey", "asoft",
          "aval", "afin", "act", "head", "argmax")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _one(rows: list[dict[str, str]], case: str, rep: int) -> dict[str, str]:
    found = [r for r in rows if r.get("case") == case and int(r.get("rep", "-1")) == rep]
    if len(found) != 1:
        raise ValueError(f"expected one {case} rep {rep} record, got {len(found)}")
    return found[0]


def verify(build: Path, sram: Path) -> dict[str, Any]:
    manifest_path, expected_path = build / "manifest.json", build / "expected.json"
    rom_path, elf_path = build / "heldout_x5_pingpong_v2.z64", build / "heldout_x5_pingpong_v2.elf"
    meta, expected = json.loads(manifest_path.read_text()), json.loads(expected_path.read_text())
    if meta.get("schema") != "tensor64-heldout-x5-pingpong-build-v2":
        raise ValueError("unexpected build schema")
    if _sha(rom_path) != meta.get("rom_sha256") or _sha(elf_path) != meta.get("elf_sha256"):
        raise ValueError("ROM/ELF digest mismatch")
    if hashlib.sha256(expected_path.read_bytes()).hexdigest() != meta.get("expected_sha256"):
        raise ValueError("host oracle digest mismatch")
    rom = rom_path.read_bytes()
    if len(rom) != meta.get("rom_bytes") or rom[:4] != bytes.fromhex("801f0705") or rom[0x3B:0x3E] != b"NZL":
        raise ValueError("ROM size/header mismatch")
    build_id = meta.get("rom_build_id", "").encode()
    if not build_id or rom.count(build_id) != 1:
        raise ValueError("embedded ROM build id mismatch")
    if meta.get("physical_upload_performed") is not False or meta.get("physical_measurement_taken") is not False:
        raise ValueError("build manifest claims physical evidence")
    if meta.get("harness") != "sol5_full_context_x5_pingpong_v2" or meta.get("full_context") != 128:
        raise ValueError("SOL5 X5 profile scope")
    if meta.get("gemv_overlay") != "rsp_gemv_pipeline_cached_wait.S" or meta.get("sol5_profile") != {
        "norm": "fused_rmsnorm_quant", "quant": "standalone_only", "batch_linears": False,
        "swiglu_execution": "prepared_cpu", "profile_contract": "complete_fused_call", "cached_act_gemv": True,
    }:
        raise ValueError("ROM does not bind the accepted video_cached_wait_build1 profile")
    if expected.get("schema") != "heldout-x5-pingpong-host-oracle-v2" or expected.get("context") != 128:
        raise ValueError("host oracle context/schema mismatch")
    traffic_steps = int(meta.get("traffic_accounting_steps", 0))
    if traffic_steps != 128 or int(meta.get("context_length", 0)) != 128:
        raise ValueError("traffic accounting must cover 127 prompt passes plus one decode pass")
    source_prompt_path = build / "source_prompts.json"
    if not source_prompt_path.is_file() or _sha(source_prompt_path) != meta.get("source_prompts_sha256"):
        raise ValueError("source prompt provenance digest mismatch")
    source_hashes = dict(meta.get("source_sha256", {}))
    if source_hashes.get("prompts.bin") != meta.get("prompts_sha256"):
        raise ValueError("runtime prompt digest binding mismatch")
    fingerprint = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    if fingerprint != meta.get("source_fingerprint") or build_id.decode() != "t64rom1:x5" + fingerprint[:20]:
        raise ValueError("source fingerprint/build id mismatch")

    raw_text, _ = read_crc_checked_payload(sram.read_bytes())
    lines = raw_text.splitlines()
    if not any(line == "META,schema=heldout_x5_pingpong_v2" for line in lines):
        raise ValueError("guest telemetry schema missing")
    if "T64BENCH,HELDOUT_X5_DONE,1" not in lines or "STATUS,heldout_x5_pingpong,passed" not in lines:
        raise ValueError("guest did not emit final completion")
    if any(line.startswith("T64BENCH,CRASH,") or line.startswith("ERROR,") for line in lines):
        raise ValueError("guest error or crash record present")
    pi = [attributes(line, "T64BENCH,X5_PI,") for line in lines if line.startswith("T64BENCH,X5_PI,")]
    if len(pi) != 1 or pi[0] != {"lat": "5", "pwd": "5", "pgs": "15", "rls": "1"}:
        raise ValueError("DOM1 timing write/readback missing or wrong")
    geometry = [attributes(line, "T64BENCH,X5_SD_GEOMETRY,") for line in lines if line.startswith("T64BENCH,X5_SD_GEOMETRY,")]
    if len(geometry) != 1 or geometry[0].get("read_only") != "1":
        raise ValueError("SD read-only geometry guard missing")
    contract = [attributes(line, "T64BENCH,SOL5_CONTRACT,") for line in lines
                if line.startswith("T64BENCH,SOL5_CONTRACT,")]
    if contract != [{"norm": "fused_rmsnorm_quant", "quant": "standalone_only", "profile": "complete_fused_call",
                     "context": "128", "embed": "token_plus_step", "act": "swiglu_plus_both_residuals"}]:
        raise ValueError("SOL5 numerical/profile contract row missing or changed")
    sol5_profile = [attributes(line, "T64BENCH,X5_SOL5_PROFILE,") for line in lines
                    if line.startswith("T64BENCH,X5_SOL5_PROFILE,")]
    if sol5_profile != [{"library": "video_cached_wait_build1", "gemv_overlay": "scaled_gemv_cached_wait",
                         "batch_linears": "0", "swiglu_execution": "prepared_cpu", "profile_core": "1"}]:
        raise ValueError("SOL5 library identity row missing or changed")
    video = [attributes(line, "T64BENCH,SOL5_VIDEO,") for line in lines if line.startswith("T64BENCH,SOL5_VIDEO,")]
    if len(video) != 1 or any(video[0].get(k) != v for k, v in
                              {"hz": "1", "width": "256", "height": "240", "framebuffer_bytes": "122880"}.items()) \
       or int(video[0].get("beats", "0")) < 1 or int(video[0].get("irq_ticks", "0")) <= 0:
        raise ValueError("SOL5 video heartbeat evidence missing")

    token_rows = [attributes(line, "T64BENCH,E2E_TOK,") for line in lines if line.startswith("T64BENCH,E2E_TOK,")]
    stage_rows = [attributes(line, "T64BENCH,E2E_STAGES,") for line in lines if line.startswith("T64BENCH,E2E_STAGES,")]
    account_rows = [attributes(line, "T64BENCH,SOL5_ACCOUNT,") for line in lines if line.startswith("T64BENCH,SOL5_ACCOUNT,")]
    io_rows = [attributes(line, "T64BENCH,X5_CASE_IO,") for line in lines if line.startswith("T64BENCH,X5_CASE_IO,")]
    boundary_rows = [attributes(line, "T64BENCH,X5_LAYER_BOUNDARY,") for line in lines
                     if line.startswith("T64BENCH,X5_LAYER_BOUNDARY,")]
    reps = meta.get("repetitions_per_case")
    if not isinstance(reps, int) or not 1 <= reps <= 9:
        raise ValueError("manifest repetitions_per_case missing or out of range")
    if [(r.get("case"), int(r.get("rep", "-1"))) for r in token_rows] != [(c, k) for k in range(reps) for c in CASE_IDS]:
        raise ValueError("token records are not the manifest's reps x cases interleaved order")
    if not (len(token_rows) == len(stage_rows) == len(account_rows) == len(io_rows) == 3 * reps):
        raise ValueError(f"expected three cases x {reps} repetitions for token/stage/account/I/O records")
    ticks_per_sec = int(next((r.get("ticks_per_sec") for r in io_rows if r.get("ticks_per_sec")), "0"))
    if ticks_per_sec <= 0:
        raise ValueError("invalid guest Count frequency")
    expected_map = expected.get("cases", {})
    reports: dict[str, Any] = {}
    for case in CASE_IDS:
        runs = []
        for rep in range(reps):
            tok = _one(token_rows, case, rep)
            exp = expected_map.get(case)
            if not exp or int(tok.get("id", "-1")) != int(exp["token_id"]) or tok.get("crc", "").lower() != exp["logits_crc32"].lower():
                raise ValueError(f"decoded token/logit CRC mismatch for {case} rep {rep}")
            if int(tok.get("ctx", "-1")) != 128 or ((int(tok["end"]) - int(tok["start"])) & 0xFFFFFFFF) != int(tok["ticks"]):
                raise ValueError(f"token context/timing mismatch for {case} rep {rep}")
            stages = _one(stage_rows, case, rep)
            if stages.get("scope") != "decode" or int(stages.get("tokens", "0")) != 1 or \
               set(stages) - {"case", "rep", "scope", "tokens"} != set(STAGES):
                raise ValueError(f"stage row incomplete for {case} rep {rep}")
            stage_sum = sum(int(stages[k]) for k in STAGES)
            account = _one(account_rows, case, rep)
            if int(account.get("tokens", "0")) != 1 or int(account.get("stage_ticks", "-1")) != stage_sum or \
               int(account.get("total_ticks", "-1")) != int(tok.get("compute_ticks", "-2")) or \
               int(account.get("unattributed_ticks", "-1")) != int(account["total_ticks"]) - stage_sum:
                raise ValueError(f"stage accounting mismatch for {case} rep {rep}")
            io = _one(io_rows, case, rep)
            pi_bytes, pi_window = int(io["pi_bytes"]), int(io["pi_window_ticks"])
            sd_count, sd_total = int(io["sd_reads"]), int(io["sd_ticks"])
            high = int(io["rdram_highwater_bytes"])
            if int(io.get("traffic_steps", "-1")) != traffic_steps:
                raise ValueError(f"traffic step count mismatch for {case} rep {rep}")
            if high > RDRAM_LIMIT:
                raise ValueError(f"RDRAM safety limit exceeded: {high} > {RDRAM_LIMIT}")
            expected_sd = 8 * traffic_steps if case == "x5_pingpong_sd8" else 0
            expected_pi = 0 if case == "ctrl_resident" else int(meta["x5_pi_bytes_per_token"]) * traffic_steps
            if sd_count != expected_sd or pi_bytes != expected_pi:
                raise ValueError(f"traffic count mismatch for {case} rep {rep}: PI={pi_bytes}, SD={sd_count}")
            if (pi_bytes == 0) != (pi_window == 0) or (case == "x5_pingpong_sd8" and sd_total <= 0):
                raise ValueError(f"missing traffic timing for {case} rep {rep}")
            pi_mb_s = None if not pi_window else pi_bytes * ticks_per_sec / (pi_window * 1_000_000.0)
            boundaries = [b for b in boundary_rows if b.get("case") == case and int(b.get("rep", "-1")) == rep]
            if case == "ctrl_resident":
                if boundaries:
                    raise ValueError("resident control unexpectedly logged streamed-layer boundaries")
            else:
                if len(boundaries) != 12:
                    raise ValueError(f"expected 12 decode layer boundaries for {case} rep {rep}")
                seen_boundaries = set()
                for b in boundaries:
                    if b.get("token") != "127":
                        raise ValueError("layer-boundary row is not for the decoded token")
                    key = (int(b["group"]), int(b["pass"]), int(b["layer"]))
                    if key in seen_boundaries or key not in {(g, p, l) for g in range(2) for p in range(2) for l in range(3)}:
                        raise ValueError("layer-boundary coverage is duplicate or outside the X5 schedule")
                    seen_boundaries.add(key)
                    cold = key[1] == 0 and key[2] == 0
                    if int(b["cold_group_start"]) != int(cold):
                        raise ValueError("cold group-start marker is wrong")
                    loaded = key[1] == 0
                    if int(b["loaded"]) != int(loaded) or int(b["reused"]) != int(not loaded):
                        raise ValueError("first-loop DMA / second-loop group reuse marker is wrong")
                    if not loaded and (int(b["pi_transfer_ticks"]) or int(b["wait_ticks"])):
                        raise ValueError("reused layer reports a new PI transfer or wait")
                if len(seen_boundaries) != 12:
                    raise ValueError("incomplete X5 layer-boundary schedule")
            runs.append({
                "rep": rep, "ms_per_decoded_token": int(tok["ticks"]) * 1000.0 / ticks_per_sec,
                "decoded_token_id": int(tok["id"]), "logits_crc32": tok["crc"].lower(),
                "stage_ticks": {name: int(stages[name]) for name in STAGES},
                "stage_sum_ticks": stage_sum, "unattributed_ticks": int(account["unattributed_ticks"]),
                "compute_ticks": int(tok["compute_ticks"]), "sol5_contract": contract[0],
                "decode_layer_boundaries": boundaries,
                "traffic_accounting_steps": traffic_steps,
                "pi_bytes_per_token": pi_bytes // traffic_steps,
                "pi_effective_issue_to_fence_MB_s": pi_mb_s,
                "pi_wait_ticks": int(io["pi_wait_ticks"]), "sd_reads_per_token": sd_count // traffic_steps,
                "sd_ticks": sd_total, "sd_ticks_per_traffic_step": sd_total / traffic_steps,
                "sd_checksum": io["sd_checksum"], "rdram_highwater_bytes": high,
            })
        reports[case] = runs
    final = [attributes(line, "T64BENCH,X5_FINAL,") for line in lines if line.startswith("T64BENCH,X5_FINAL,")]
    if len(final) != 1 or final[0].get("guards") != "1" or int(final[0].get("rdram_highwater_bytes", "0")) > RDRAM_LIMIT:
        raise ValueError("final guards/RDRAM high-water failed")
    return {"schema": "heldout-x5-pingpong-physical-capture-v2", "status": "accepted_bit_exact",
            "evidence_class": "physical-console capture; timing claims valid only when this verifier runs on a real SC64 HIL capture",
            "rom_sha256": meta["rom_sha256"], "context": 128, "traffic_accounting_steps": traffic_steps,
            "ticks_per_sec": ticks_per_sec,
            "rdram_safety_limit_bytes": RDRAM_LIMIT, "cases": reports, "final": final[0]}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--sram", required=True, type=Path, help="captured telemetry.sav")
    a = ap.parse_args()
    print(json.dumps(verify(a.build, a.sram), indent=2, sort_keys=True))
