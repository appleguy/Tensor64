#!/usr/bin/env python3
"""Strictly verify and summarize one stock-timing probe capture.

The verifier checks build provenance, exact case order, raw Count arithmetic,
checksums, DMA status, memory map, VI blanking, and static register invariance.
Prediction comparison is optional and never determines physical evidence class.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import run_rdram_probe_physical as physical_runner  # noqa: E402

TOKEN = "T64RDRAMSTOCK,"
COUNT_HZ = 46_875_000
MIB = 1024 * 1024
SLICE_BYTES = 2 * MIB
CPU_BYTES = 64 * 1024
SP_BYTES = 256 * 1024
PI_BYTES = 256 * 1024
PI_ASSET_BYTES = 327680
SP_XFER_BYTES = 1024
ROM_ID = "t64_rdram_stock_probe_v2"
RUN_META_SCHEMA = "t64_rdram_probe_run_meta_v2"
EXPECTED_CONSOLE_ID = "SC64A9NQ69"
REG_FIELDS = ("r2_delay", "r3_mode", "r4_ref_interval", "r5_ref_row",
              "r6_ras_interval", "r8_addr_select", "r9_manuf")
# RDRAM register 5 is the next-refresh row/bank cursor; preserve it in records,
# but do not treat its autonomous movement as a configuration write.
REG_STATIC_FIELDS = tuple(name for name in REG_FIELDS if name != "r5_ref_row")
RI_STABLE = ("mode", "config", "select", "refresh", "latency")
RI_READABLE_STATUS = ("rerror",)
FAMILY_IDS = {
    "loop_control": 0,
    "row_hit": 1,
    "row_miss": 2,
    "cached_fill": 3,
    "uncached_seq_read": 4,
    "uncached_seq_write": 5,
    "pi_to_rdram": 6,
    "sp_rdram_to_dmem": 7,
    "sp_dmem_to_rdram": 8,
}
PREDICTION_METRICS = {
    "loop_control": "median_raw_count_ticks_per_operation",
    "row_hit": "median_overhead_subtracted_count_ticks_per_operation",
    "row_miss": "median_overhead_subtracted_count_ticks_per_operation",
    "cached_fill": "median_raw_count_ticks_per_operation",
    "uncached_seq_read": "median_raw_count_ticks_per_operation",
    "uncached_seq_write": "median_raw_count_ticks_per_operation",
    "pi_to_rdram": "median_raw_count_ticks_per_operation",
    "sp_rdram_to_dmem": "median_raw_count_ticks_per_operation",
    "sp_dmem_to_rdram": "median_raw_count_ticks_per_operation",
}
MAX_PREDICTION_RELATIVE_WIDTH = 0.40
STOCK_TICK_CLASS = "SIM-TICK-PHYS-CALIBRATED"
STOCK_TICK_STATUS = "frozen"
MAX_HELDOUT_MAX_RELATIVE_ERROR = 0.10


class VerifyError(ValueError):
    pass


def _revalidate_saved_tick_preregistration(receipt: dict, receipt_path: Path,
                                           case_list: dict, prediction: dict) -> dict:
    """Reopen the exact frozen inputs and validate their committed Tick evidence chain."""
    if not isinstance(case_list, dict) or not isinstance(prediction, dict):
        raise VerifyError("Tick case list and prediction must be JSON objects")
    if receipt.get("schema") != "t64_rdram_stock_build_receipt_v1":
        raise VerifyError("unsupported stock build receipt schema")
    case_list_path = receipt_path.resolve().parent / "case_list.json"
    try:
        saved_cases = json.loads(case_list_path.read_text(encoding="utf-8"))
        prediction_name = receipt.get("prediction_path")
        if not isinstance(prediction_name, str) or not prediction_name:
            raise VerifyError("build receipt has no frozen Tick prediction path")
        prediction_path = Path(prediction_name).expanduser().resolve()
        saved_prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VerifyError(f"cannot reopen frozen Tick inputs: {exc}") from exc
    if saved_cases != case_list:
        raise VerifyError("loaded case list differs from build-dir case_list.json")
    if receipt.get("case_list_sha256") != hashlib.sha256(
            json.dumps(saved_cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
        raise VerifyError("saved Tick case list differs from build receipt")
    prediction_body = {key: value for key, value in prediction.items() if key != "sha256"}
    prediction_sha = sha256(prediction_path)
    if (not isinstance(saved_prediction, dict) or saved_prediction != prediction_body or
            receipt.get("prediction_sha256") != prediction_sha or prediction.get("sha256") != prediction_sha):
        raise VerifyError("loaded Tick prediction differs from the saved frozen prediction")
    try:
        validated = physical_runner.validate_stock_tick_preregistration(receipt, receipt_path)
    except (OSError, ValueError) as exc:
        raise VerifyError(f"Tick preregistration chain failed revalidation: {exc}") from exc
    if not isinstance(validated, dict):
        raise VerifyError("Tick preregistration validator returned no evidence summary")
    return validated


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in text.split(","):
        if "=" in part:
            key, _, value = part.partition("=")
            out[key] = value
    return out


def parse_series(value: str, count: int, what: str, base: int = 10) -> list[int]:
    parts = value.split(":")
    if len(parts) != count:
        raise VerifyError(f"{what}: expected {count} values, got {len(parts)}")
    try:
        return [int(part, base) for part in parts]
    except ValueError as exc:
        raise VerifyError(f"{what}: invalid integer series") from exc


def payload(size: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < size:
        out.extend(hashlib.sha256(b"Tensor64-PI-benchmark-v1" + counter.to_bytes(8, "big")).digest())
        counter += 1
    return bytes(out[:size])


def word_pattern(slice_index: int, word: int) -> int:
    return (0x13570000 ^ (slice_index * 0x01010101) ^ (word * 0x9E3779B9)) & 0xFFFFFFFF


def write_pattern(slice_index: int, word: int) -> int:
    return (0xA5000000 ^ (slice_index * 0x00010001) ^ word) & 0xFFFFFFFF


def sp_dmem_pattern(word: int) -> int:
    return (0xC64A5000 ^ (word * 0x01010101)) & 0xFFFFFFFF


def crc_words(words: list[int]) -> int:
    return zlib.crc32(b"".join(word.to_bytes(4, "big") for word in words)) & 0xFFFFFFFF


def expected_digest(case: dict, pi_window: bytes) -> int:
    family = case["family"]
    operations = case["operations"]
    if family == "loop_control":
        a = 0x10203040
        b = 0x10203040 ^ (16 * 0x01010101)
        return crc_words([a if i % 2 == 0 else b for i in range(operations)])
    if family in ("row_hit", "row_miss"):
        s = case["slice"]
        cpu_base = s * SLICE_BYTES + 0x80000
        a = word_pattern(s, (case["address"] - cpu_base) // 4)
        b = word_pattern(s, (case["aux"] - cpu_base) // 4)
        return crc_words([a if i % 2 == 0 else b for i in range(operations)])
    if family == "cached_fill":
        cpu_base = case["slice"] * SLICE_BYTES + 0x80000
        first_word = (case["address"] - cpu_base) // 4
        return crc_words([word_pattern(case["slice"], first_word + i * 4) for i in range(operations)])
    if family == "uncached_seq_read":
        cpu_base = case["slice"] * SLICE_BYTES + 0x80000
        first_word = (case["address"] - cpu_base) // 4
        return crc_words([word_pattern(case["slice"], first_word + i) for i in range(operations)])
    if family == "uncached_seq_write":
        return crc_words([write_pattern(case["slice"], i) for i in range(operations)])
    if family == "pi_to_rdram":
        return zlib.crc32(pi_window) & 0xFFFFFFFF
    if family == "sp_rdram_to_dmem":
        return crc_words([word_pattern(case["slice"] + 11, i) for i in range(SP_BYTES // 4)])
    if family == "sp_dmem_to_rdram":
        return crc_words([sp_dmem_pattern(i % (SP_XFER_BYTES // 4)) for i in range(SP_BYTES // 4)])
    raise VerifyError(f"unknown family {family!r}")


def prediction_metric(case: dict, raw_ticks: list[int], loop_ticks_per_op: float) -> float:
    per_op = statistics.median(raw_ticks) / case["operations"]
    if case["family"] in ("row_hit", "row_miss"):
        return per_op - loop_ticks_per_op
    return per_op


def _run_artifact(run_dir: Path, value: str, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise VerifyError(f"run metadata is missing {label} artifact path")
    relative = Path(value)
    if relative.is_absolute():
        raise VerifyError(f"run metadata {label} artifact path must be relative")
    root = run_dir.resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise VerifyError(f"run metadata {label} artifact escapes its run directory")
    if not path.is_file():
        raise VerifyError(f"run metadata {label} artifact is missing: {value}")
    return path


def _check_artifact(run_dir: Path, record: dict, path_key: str, sha_key: str,
                    size_key: str | None, label: str) -> Path:
    path = _run_artifact(run_dir, record.get(path_key), label)
    if record.get(sha_key) != sha256(path):
        raise VerifyError(f"run metadata {label} artifact SHA-256 mismatch")
    if size_key and int(record.get(size_key, -1)) != path.stat().st_size:
        raise VerifyError(f"run metadata {label} artifact size mismatch")
    return path


def _require_private_path(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    private_root = physical_runner.PRIVATE_ROOT.expanduser().resolve()
    try:
        resolved.relative_to(private_root)
    except ValueError as exc:
        raise VerifyError(f"{label} must remain under Tensor64-Private") from exc
    return resolved


def _ftdi_port_serial(port: object) -> str | None:
    if not isinstance(port, str):
        return None
    match = re.fullmatch(r"ftdi://s:0x0403:0x6014:([A-Za-z0-9_-]+)", port)
    return match.group(1) if match else None


def evidence_class_from_run_meta(run_meta: dict | None, run_meta_path: Path | None,
                                 capture_path: Path | None, receipt_path: Path | None,
                                 receipt: dict, case_list: dict) -> str:
    """Derive physical evidence only from the runner's complete, hash-bound record."""
    if run_meta is None:
        if run_meta_path is not None:
            raise VerifyError("run metadata path was supplied but no record was loaded")
        return "UNBOUND"
    if not isinstance(run_meta, dict):
        raise VerifyError("run metadata must be a JSON object")
    if run_meta_path is None or capture_path is None or receipt_path is None:
        raise VerifyError("physical classification requires run metadata, capture, and build receipt paths")
    run_meta_path = _require_private_path(run_meta_path, "run metadata")
    capture_path = _require_private_path(capture_path, "capture log")
    receipt_path = _require_private_path(receipt_path, "build receipt")
    if (receipt.get("schema") != "t64_rdram_stock_build_receipt_v1" or
            receipt.get("dirty_sources") is not False):
        raise VerifyError("physical classification requires the clean stock build receipt")
    if run_meta.get("schema") != RUN_META_SCHEMA:
        raise VerifyError("unsupported physical-run metadata schema")
    try:
        if not run_meta_path.is_file() or json.loads(run_meta_path.read_text(encoding="utf-8")) != run_meta:
            raise VerifyError("loaded run metadata differs from the saved runner record")
        if not receipt_path.is_file() or json.loads(receipt_path.read_text(encoding="utf-8")) != receipt:
            raise VerifyError("loaded build receipt differs from the saved build record")
    except (OSError, json.JSONDecodeError) as exc:
        raise VerifyError("run metadata or build receipt is not valid JSON") from exc
    if (run_meta.get("status") != "captured" or run_meta.get("terminal") != "DONE" or
            run_meta.get("physical_run_performed") is not True):
        raise VerifyError("run metadata does not record a completed physical probe")
    if run_meta.get("done_prefix") != "T64RDRAMSTOCK,DONE":
        raise VerifyError("run metadata done-prefix is not the stock RDRAM probe")
    candidate_commit = receipt.get("source_commit_full")
    if (not isinstance(candidate_commit, str) or len(candidate_commit) != 40 or
            any(ch not in "0123456789abcdef" for ch in candidate_commit) or
            run_meta.get("candidate_source_commit") != candidate_commit):
        raise VerifyError("run metadata candidate source commit differs from the build receipt")
    repo_commit = run_meta.get("repo_commit")
    if (not isinstance(repo_commit, str) or len(repo_commit) != 40 or
            any(ch not in "0123456789abcdef" for ch in repo_commit)):
        raise VerifyError("run metadata does not pin the repository commit used for capture")
    runner_path = receipt.get("physical_runner_path")
    runner_sha = receipt.get("physical_runner_sha256")
    if (runner_path != "scripts/run_rdram_probe_physical.py" or
            run_meta.get("runner_path") != runner_path or
            run_meta.get("runner_sha256") != runner_sha):
        raise VerifyError("run metadata runner pin differs from the build receipt")
    recorded_receipt_path = Path(str(run_meta.get("build_receipt_path", "")))
    if (not recorded_receipt_path.is_absolute() or
            recorded_receipt_path.resolve() != receipt_path.resolve() or
            run_meta.get("build_receipt_sha256") != sha256(receipt_path)):
        raise VerifyError("run metadata build receipt path/hash differs from --build-dir")
    rom_path = Path(str(run_meta.get("rom", "")))
    receipt_rom_path = Path(str(receipt.get("rom", "")))
    if (not rom_path.is_absolute() or not receipt_rom_path.is_absolute() or
            rom_path.resolve() != receipt_rom_path.resolve()):
        raise VerifyError("run metadata ROM path differs from the build receipt")
    receipt_rom_path = _require_private_path(receipt_rom_path, "stock ROM")
    if (run_meta.get("rom_sha256") != receipt.get("rom_sha256") or
            int(run_meta.get("rom_bytes", -1)) != int(receipt.get("rom_bytes", -2))):
        raise VerifyError("run metadata final ROM hash/size differs from the build receipt")
    if (not receipt_rom_path.is_file() or sha256(receipt_rom_path) != receipt.get("rom_sha256") or
            receipt_rom_path.stat().st_size != int(receipt.get("rom_bytes", -1))):
        raise VerifyError("build receipt final ROM bytes do not verify")
    identity = run_meta.get("console_identity")
    if run_meta.get("uploaded") is not True:
        raise VerifyError("run metadata does not confirm ROM upload")
    if (run_meta.get("console_id_expected") != EXPECTED_CONSOLE_ID or
            _ftdi_port_serial(run_meta.get("port")) != EXPECTED_CONSOLE_ID):
        raise VerifyError("run metadata FTDI port serial does not match the expected console")
    if not isinstance(identity, str) or not identity.startswith("SC64 identify:"):
        raise VerifyError("run metadata is missing the SC64 identify response")

    run_dir = run_meta_path.resolve().parent
    upload = run_meta.get("upload")
    if not isinstance(upload, dict) or upload.get("returncode") != 0 or upload.get("status") != "passed":
        raise VerifyError("run metadata has no successful ROM upload record")
    _check_artifact(run_dir, upload, "log_path", "log_sha256", "log_bytes", "upload log")

    readback = run_meta.get("upload_readback")
    if not isinstance(readback, dict) or readback.get("returncode") != 0 or readback.get("status") != "passed":
        raise VerifyError("run metadata has no successful ROM readback record")
    if (int(readback.get("address", -1)) != 0 or
            int(readback.get("bytes", -1)) != int(receipt.get("rom_bytes", -2)) or
            readback.get("sha256") != receipt.get("rom_sha256")):
        raise VerifyError("SC64 ROM readback does not match the final build image")
    _check_artifact(run_dir, readback, "path", "sha256", "bytes", "ROM readback")
    _check_artifact(run_dir, readback, "log_path", "log_sha256", "log_bytes", "readback log")

    capture = run_meta.get("capture_log")
    if not isinstance(capture, dict):
        raise VerifyError("run metadata has no capture log record")
    recorded_capture = _check_artifact(run_dir, capture, "path", "sha256", "bytes", "capture log")
    if recorded_capture != capture_path.resolve():
        raise VerifyError("run metadata capture path differs from --capture")
    return "MEASURED-PHYS"


def verify(log_text: str, receipt: dict, case_list: dict, prediction: dict | None = None, *,
           run_meta: dict | None = None, run_meta_path: Path | None = None,
           capture_path: Path | None = None, receipt_path: Path | None = None,
           prediction_error: str | None = None) -> dict:
    evidence_class = evidence_class_from_run_meta(
        run_meta, run_meta_path, capture_path, receipt_path, receipt, case_list)
    reps = int(case_list["reps"])
    cases = case_list["cases"]
    slices = case_list["slices"]
    records: list[tuple[str, str, str]] = []
    for line in log_text.splitlines():
        at = line.find(TOKEN)
        if at < 0:
            continue
        raw = line[at:].rstrip("\r\n")
        body = raw[len(TOKEN):]
        kind, _, rest = body.partition(",")
        records.append((kind, rest, raw + "\n"))
    if not records or records[0][0] != "START":
        raise VerifyError("first probe record must be T64RDRAMSTOCK,START")
    kinds = [r[0] for r in records]
    if kinds[:2] != ["START", "META"]:
        raise VerifyError("START and META must be the first two probe records")
    for kind, expected_count in {
        "START": 1, "META": 1, "MAP": 4, "ADDR": 19, "REG": 8,
        "RI": 2, "DOM1": 2, "VI": 2, "PI_ASSET": 1,
        "ORDER": (len(cases) + 4) // 5, "VICHECK": len(cases),
        "CASE": len(cases), "DONE": 1,
    }.items():
        if kinds.count(kind) != expected_count:
            raise VerifyError(f"expected {expected_count} {kind} records, got {kinds.count(kind)}")
    known = {"START", "META", "MAP", "ADDR", "REG", "RI", "DOM1", "VI", "PI_ASSET",
             "ORDER", "VICHECK", "CASE", "DONE", "AUX_IDLE", "ERROR"}
    unknown = sorted(set(kinds) - known)
    if unknown:
        raise VerifyError("unknown record kinds: " + ", ".join(unknown))
    if "ERROR" in kinds:
        raise VerifyError("capture contains ERROR record(s)")
    done_at = kinds.index("DONE")
    if any(kind != "AUX_IDLE" for kind in kinds[done_at + 1:]):
        raise VerifyError("non-AUX record appears after DONE")

    start = fields(next(r[1] for r in records if r[0] == "START"))
    if start.get("rom") != ROM_ID:
        raise VerifyError("START ROM identity differs from the stock RDRAM probe v2")
    meta = fields(next(r[1] for r in records if r[0] == "META"))
    if meta.get("schema") != "t64_rdram_stock_timing_v2":
        raise VerifyError("unsupported probe schema")
    if meta.get("build_id") != receipt.get("build_id"):
        raise VerifyError("META build_id differs from build receipt")
    if int(meta.get("count_hz", "0")) != COUNT_HZ:
        raise VerifyError("Count frequency declaration mismatch")
    if int(meta.get("reps", "0")) != reps or int(meta.get("cases", "0")) != len(cases):
        raise VerifyError("META repetition/case count mismatch")
    if int(meta.get("memory_size", "0")) != 8 * MIB or meta.get("expanded") != "1":
        raise VerifyError("capture is not from an 8 MiB Expansion Pak system")
    if meta.get("usb_log") != "1":
        raise VerifyError("ROM did not confirm USB log initialization")
    if int(meta.get("seed", "0"), 0) != case_list["seed"]:
        raise VerifyError("case shuffle seed mismatch")

    build_id = receipt.get("build_id")
    if not build_id or not receipt.get("rom_sha256"):
        raise VerifyError("build receipt is missing build identity or ROM hash")
    if receipt.get("case_list_sha256") != hashlib.sha256(
            json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
        raise VerifyError("receipt case-list digest mismatch")
    map_records = [fields(rest) for kind, rest, _ in records if kind == "MAP"]
    for i, (entry, actual) in enumerate(zip(slices, map_records, strict=True)):
        if (int(actual["slice"]) != i or int(actual["base"], 16) != entry["base"] or
                int(actual["bytes"]) != entry["bytes"] or int(actual["selector"]) != entry["selector"] or
                int(actual["chip"]) != 2 * i or int(actual["id"]) != entry["device_id"]):
            raise VerifyError(f"slice {i} map differs from the build contract")

    addr_records = {f["name"]: f for kind, rest, _ in records if kind == "ADDR" for f in [fields(rest)]}
    heap = int(addr_records["heap_end"]["phys"], 16)
    stack = int(addr_records["stack"]["phys"], 16)
    if heap >= 0x80000 or not (0x7E0000 <= stack < 0x800000):
        raise VerifyError("runtime boundary overlaps one or more probe windows")
    expected_addrs: dict[str, tuple[int, int]] = {}
    for s in range(4):
        base = s * SLICE_BYTES
        expected_addrs.update({
            f"cpu_s{s}": (base + 0x80000, CPU_BYTES),
            f"write_s{s}": (base + 0x90000, CPU_BYTES),
            f"sp_s{s}": (base + 0xA0000, SP_BYTES),
            f"pi_s{s}": (base + 0x100000, PI_BYTES),
        })
    for name, (phys, size) in expected_addrs.items():
        got = addr_records.get(name)
        if not got or (int(got["phys"], 16), int(got["bytes"])) != (phys, size):
            raise VerifyError(f"address record mismatch for {name}")

    reg_by_key = {}
    for kind, rest, _ in records:
        if kind != "REG":
            continue
        f = fields(rest)
        key = (f["snapshot"], int(f["slice"]))
        if key in reg_by_key:
            raise VerifyError(f"duplicate RDRAM register snapshot {key}")
        reg_by_key[key] = f
    for s, entry in enumerate(slices):
        boot = reg_by_key[("boot", s)]
        end = reg_by_key[("end", s)]
        for f in (boot, end):
            if int(f["selector"]) != entry["selector"] or int(f["chip"]) != 2 * s or int(f["id"]) != entry["device_id"]:
                raise VerifyError(f"slice {s} register header disagrees with the address map")
            reg_fields = {key for key in f if key.startswith("r")}
            if reg_fields != set(REG_FIELDS):
                raise VerifyError(f"slice {s} RDRAM register snapshot has missing or unknown raw IDs")
        for name in REG_STATIC_FIELDS:
            if boot[name] != end[name]:
                raise VerifyError(f"RDRAM register changed: slice {s} {name}")

    ri = {fields(rest)["snapshot"]: fields(rest) for kind, rest, _ in records if kind == "RI"}
    for name in RI_STABLE:
        if ri["boot"][name] != ri["end"][name]:
            raise VerifyError(f"RI timing register changed: {name}")
    # RI_WERROR is documented write-only. Preserve it in ri_registers below,
    # but do not interpret its readback or use it as an acceptance gate.
    for name in RI_READABLE_STATUS:
        if ri["boot"][name] != ri["end"][name]:
            raise VerifyError(f"documented-readable RI status changed: {name}")
    dom1 = {fields(rest)["snapshot"]: fields(rest) for kind, rest, _ in records if kind == "DOM1"}
    if any(dom1["boot"][name] != dom1["end"][name] for name in ("lat", "pwd", "pgs", "rls")):
        raise VerifyError("PI DOM1 timing tuple changed during probe")
    pi_tuple = tuple(int(dom1["boot"][k]) for k in ("lat", "pwd", "pgs", "rls"))
    pi_in_domain = pi_tuple == (5, 5, 15, 1)

    vi = [fields(rest) for kind, rest, _ in records if kind == "VI"]
    if {f["snapshot"] for f in vi} != {"boot", "end"}:
        raise VerifyError("VI snapshot labels are not exactly boot and end")
    if any(int(f["control"], 16) != 0 for f in vi):
        raise VerifyError("VI control was not zero at the boot/end checks")
    vichecks = [fields(rest) for kind, rest, _ in records if kind == "VICHECK"]
    if len(vichecks) != len(cases) or any(int(f["control"], 16) != 0 for f in vichecks):
        raise VerifyError("at least one timed case did not confirm VI off")
    if [f["case"] for f in vichecks] != [c["name"] for c in cases]:
        raise VerifyError("VI checks do not correspond one-to-one with execution order")

    pi_asset = fields(next(rest for kind, rest, _ in records if kind == "PI_ASSET"))
    source = int(pi_asset["source_phys"], 16)
    asset_base = int(pi_asset["asset_phys"], 16)
    offset = int(pi_asset["offset"])
    if int(pi_asset["bytes"]) != PI_BYTES or int(pi_asset["transfer_bytes"]) != PI_BYTES:
        raise VerifyError("PI payload length differs from the fixed 256 KiB contract")
    if int(pi_asset["asset_size"]) != PI_ASSET_BYTES or source != asset_base + offset:
        raise VerifyError("PI source address or asset size is invalid")
    if offset != ((0x10000 - (asset_base & 0xFFFF)) & 0xFFFF) or offset + PI_BYTES > PI_ASSET_BYTES:
        raise VerifyError("PI source is not the deterministic aligned asset window")
    pi_window = payload(PI_ASSET_BYTES)[offset:offset + PI_BYTES]
    pi_crc = zlib.crc32(pi_window) & 0xFFFFFFFF
    if int(pi_asset["ref_crc32"], 16) != pi_crc:
        raise VerifyError("PI asset reference checksum differs from deterministic host payload")
    pi_addr = addr_records.get("pi_source")
    if not pi_addr or int(pi_addr["phys"], 16) != source or int(pi_addr["asset_base"], 16) != asset_base:
        raise VerifyError("PI source ADDR record differs from PI_ASSET record")

    order: list[str] = []
    for kind, rest, _ in records:
        if kind == "ORDER":
            f = fields(rest)
            if int(f["start"]) != len(order):
                raise VerifyError("ORDER records are not contiguous")
            order.extend(f["names"].split(":"))
    expected_order = [c["name"] for c in cases]
    if order != expected_order:
        raise VerifyError("recorded case order differs from generated case list")

    cases_seen: dict[str, dict] = {}
    case_order: list[str] = []
    for kind, rest, _ in records:
        if kind != "CASE":
            continue
        f = fields(rest)
        name = f.get("name", "")
        if name in cases_seen:
            raise VerifyError(f"duplicate case record {name}")
        cases_seen[name] = f
        case_order.append(name)
    if set(cases_seen) != {c["name"] for c in cases}:
        raise VerifyError("capture case set does not exactly match the case list")
    if case_order != [c["name"] for c in cases]:
        raise VerifyError("CASE records are not emitted in the declared execution order")

    loop_case = next(c for c in cases if c["family"] == "loop_control")
    loop_raw = parse_series(cases_seen[loop_case["name"]]["ticks"], reps, "loop ticks")
    loop_ticks_per_op = statistics.median(loop_raw) / loop_case["operations"]
    summary_cases: dict[str, dict] = {}
    for case in cases:
        f = cases_seen[case["name"]]
        expected_properties = {
            "family": FAMILY_IDS[case["family"]],
            "slice": case["slice"],
            "selector": case["selector"],
            "address": case["address"],
            "aux": case["aux"],
            "operations": case["operations"],
            "bytes": case["bytes"],
            "transfer_bytes": case["transfer_bytes"],
        }
        for key, expected in expected_properties.items():
            actual = int(f[key], 16) if key in ("address", "aux") else int(f[key])
            if actual != expected:
                raise VerifyError(f"{case['name']}: {key} mismatch")
        starts = parse_series(f["start"], reps, f"{case['name']} start")
        ends = parse_series(f["end"], reps, f"{case['name']} end")
        ticks = parse_series(f["ticks"], reps, f"{case['name']} ticks")
        checksums = parse_series(f["data_crc32"], reps, f"{case['name']} data CRC", 16)
        statuses = parse_series(f["status"], reps, f"{case['name']} status")
        deltas = [((end - start) & 0xFFFFFFFF) for start, end in zip(starts, ends, strict=True)]
        if deltas != ticks or any(tick == 0 for tick in ticks):
            raise VerifyError(f"{case['name']}: raw Count start/end/delta mismatch")
        if any(status != 1 for status in statuses):
            raise VerifyError(f"{case['name']}: DMA or data status is not passed in every repetition")
        want = expected_digest(case, pi_window)
        if any(checksum != want for checksum in checksums):
            raise VerifyError(f"{case['name']}: data CRC differs from deterministic input/output")
        raw_median = statistics.median(ticks)
        per_operation = [tick / case["operations"] for tick in ticks]
        bytes_per_tick = [case["bytes"] / tick for tick in ticks]
        summary_cases[case["name"]] = {
            "family": case["family"],
            "slice": case["slice"],
            "selector": case["selector"],
            "operations": case["operations"],
            "bytes_per_window": case["bytes"],
            "transfer_bytes": case["transfer_bytes"],
            "raw_start_count": starts,
            "raw_end_count": ends,
            "raw_delta_count": ticks,
            "data_crc32_hex": [f"{value:08x}" for value in checksums],
            "status": statuses,
            "median_window_ticks": raw_median,
            "median_ticks_per_operation": statistics.median(per_operation),
            "median_bytes_per_tick": statistics.median(bytes_per_tick),
            "nominal_MBps_uncalibrated": case["bytes"] * COUNT_HZ / raw_median / 1_000_000,
        }

    prediction_comparison: dict = {"status": "not_requested", "checks": [], "cross_slice_checks": {}}
    if prediction_error is not None:
        prediction_comparison = {"status": "invalid", "error": prediction_error, "checks": [],
                                 "cross_slice_checks": {}}
    elif prediction is not None:
        try:
            if not isinstance(prediction, dict):
                raise VerifyError("prediction must be a JSON object")
            prediction_sha = prediction.get("sha256")
            if (not isinstance(prediction_sha, str) or
                    receipt.get("prediction_sha256") != prediction_sha):
                raise VerifyError("optional prediction digest does not match the build receipt")
            prediction_class = prediction.get("prediction_class")
            case_predictions = prediction.get("case_predictions")
            if prediction_class == STOCK_TICK_CLASS:
                if (not isinstance(prediction.get("sim_tick"), dict) or
                        prediction["sim_tick"].get("status") != STOCK_TICK_STATUS):
                    raise VerifyError("SIM-TICK comparison is not marked frozen")
                if receipt_path is not None:
                    _revalidate_saved_tick_preregistration(receipt, receipt_path, case_list, prediction)
                elif run_meta is not None:
                    raise VerifyError("physical SIM-TICK comparison needs the build receipt path")
                names = [case["name"] for case in cases]
                if not isinstance(case_predictions, dict) or set(case_predictions) != set(names):
                    raise VerifyError("Tick case_predictions do not exactly match the build case list")
                contracts = case_predictions
                for case in cases:
                    row = contracts[case["name"]]
                    if not isinstance(row, dict):
                        raise VerifyError(f"{case['name']}: Tick prediction must be an object")
                    if (row.get("family") != case["family"] or row.get("slice") != case["slice"] or
                            row.get("metric") != PREDICTION_METRICS.get(case["family"])):
                        raise VerifyError(f"{case['name']}: Tick prediction family, slice, or metric mismatch")
                    bounds = [row.get("low"), row.get("median"), row.get("high")]
                    if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                            for value in bounds) or bounds[0] <= 0 or not bounds[0] <= bounds[1] <= bounds[2] or
                            (bounds[2] - bounds[0]) / bounds[1] > MAX_PREDICTION_RELATIVE_WIDTH):
                        raise VerifyError(f"{case['name']}: invalid or excessively wide Tick prediction bounds")
                if prediction.get("case_list_sha256") != receipt.get("case_list_sha256"):
                    raise VerifyError("Tick case_predictions are not bound to the receipt case list")
            elif prediction_class == "ANALYTIC_COUNT_TICK_BOUNDS":
                sim_tick = prediction.get("sim_tick")
                if not isinstance(sim_tick, dict) or sim_tick.get("status") != "not_applicable":
                    raise VerifyError("analytic Count bands must state that SIM-TICK is not applicable")
                rows = prediction.get("case_contract")
                if not isinstance(rows, list):
                    raise VerifyError("analytic Count comparison has no case_contract list")
                contracts = {row.get("family"): row for row in rows if isinstance(row, dict)}
                expected_families = {case["family"] for case in cases if case["family"] != "loop_control"}
                if set(contracts) != expected_families or len(contracts) != len(rows):
                    raise VerifyError("analytic Count contract does not exactly cover probe case families")
                for family, row in contracts.items():
                    bounds = [row.get("low"), row.get("high")]
                    if (row.get("metric") is None or
                            any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                                not math.isfinite(value) or value <= 0 for value in bounds) or
                            bounds[0] > bounds[1]):
                        raise VerifyError(f"{family}: invalid analytic Count comparison bounds")
            else:
                raise VerifyError("unsupported optional prediction class")

            prediction_checks = []
            values_by_family: dict[str, list[float]] = {}
            for case in cases:
                family = case["family"]
                if family == "loop_control" and case_predictions is None:
                    continue
                raw = parse_series(cases_seen[case["name"]]["ticks"], reps, f"{case['name']} ticks")
                value = prediction_metric(case, raw, loop_ticks_per_op)
                contract = contracts[case["name"]] if case_predictions is not None else contracts[family]
                if family == "pi_to_rdram" and not pi_in_domain:
                    outcome = "out_of_domain"
                else:
                    outcome = "in_bounds" if contract["low"] <= value <= contract["high"] else "outside_frozen_band"
                prediction_checks.append({"case": case["name"], "family": family, "metric": contract["metric"],
                                          "observed": value, "low": contract["low"], "high": contract["high"],
                                          "outcome": outcome,
                                          **({"predicted_median": contract["median"]} if case_predictions is not None else {})})
                ratio_bounds = prediction.get("cross_slice_ratio_bounds")
                if (isinstance(ratio_bounds, dict) and family in ratio_bounds.get("families", []) and
                        (family != "pi_to_rdram" or pi_in_domain)):
                    values_by_family.setdefault(family, []).append(value)
            cross_slice = {}
            ratio_bounds = prediction.get("cross_slice_ratio_bounds")
            if isinstance(ratio_bounds, dict):
                low, high = ratio_bounds.get("low"), ratio_bounds.get("high")
                if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                        not math.isfinite(value) for value in (low, high)) or low <= 0 or low > high):
                    raise VerifyError("invalid optional cross-slice comparison bounds")
                for family, values in values_by_family.items():
                    ratio = max(values) / min(values) if min(values) > 0 else None
                    cross_slice[family] = {"max_over_min": ratio, "low": low, "high": high,
                                           "outcome": "not_computable" if ratio is None else
                                           ("in_bounds" if low <= ratio <= high else "outside_frozen_band")}
            prediction_comparison = {
                "status": "scored", "kind": prediction_class, "sha256": prediction_sha,
                "checks": prediction_checks, "cross_slice_checks": cross_slice,
            }
        except (VerifyError, KeyError, TypeError, ValueError) as exc:
            prediction_comparison = {
                "status": "invalid", "kind": prediction.get("prediction_class")
                if isinstance(prediction, dict) else None,
                "sha256": prediction.get("sha256") if isinstance(prediction, dict) else None,
                "error": str(exc), "checks": [], "cross_slice_checks": {},
            }

    done = fields(next(rest for kind, rest, _ in records if kind == "DONE"))
    if done.get("status") != "passed" or int(done.get("cases", "-1")) != len(cases):
        raise VerifyError("DONE status/case count does not report a complete pass")
    for key in ("rdram_regs_same", "ri_timing_same", "ri_errors_same", "dom1_same", "vi_off"):
        if done.get(key) != "1":
            raise VerifyError(f"DONE reports failed invariant: {key}")
    computed_crc = 0
    for kind, _, full_line in records:
        if kind not in ("START", "META", "DONE", "AUX_IDLE"):
            computed_crc = zlib.crc32(full_line.encode(), computed_crc)
    if int(done["crc32"], 16) != computed_crc:
        raise VerifyError(f"DONE CRC {done['crc32']} does not match capture {computed_crc:08x}")

    return {
        "schema": "t64_rdram_stock_timing_summary_v2",
        "evidence_class": evidence_class,
        "build_id": build_id,
        "rom_sha256": receipt["rom_sha256"],
        "case_list_sha256": receipt["case_list_sha256"],
        "meta": meta,
        "slice_map": map_records,
        "rdram_registers": [fields(rest) for kind, rest, _ in records if kind == "REG"],
        "ri_registers": list(ri.values()),
        "pi_dom1_boot": {key: dom1["boot"][key] for key in ("lat", "pwd", "pgs", "rls")},
        "pi_comparison_domain": "in_domain" if pi_in_domain else "out_of_domain",
        "prediction_comparison": prediction_comparison,
        "cases": summary_cases,
        "capture_crc32": f"{computed_crc:08x}",
        "count_hz_calibration": "nominal only; raw CP0 Count is authoritative",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--prediction", type=Path,
                    help="optional prediction comparison; it does not gate physical evidence")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--run-meta", type=Path,
                    help="runner run_meta.json; required to derive MEASURED-PHYS")
    args = ap.parse_args()
    try:
        build_dir = _require_private_path(args.build_dir, "build directory")
        capture_path = _require_private_path(args.capture, "capture log")
        output_path = _require_private_path(args.output, "verification summary")
        receipt_path = build_dir / "build_receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        case_list = json.loads((build_dir / "case_list.json").read_text(encoding="utf-8"))
        prediction_doc = None
        prediction_error = None
        if args.prediction is not None:
            try:
                prediction_path = args.prediction.expanduser().resolve()
                recorded_prediction_path = Path(str(receipt.get("prediction_path", ""))).expanduser()
                if not recorded_prediction_path.is_absolute():
                    recorded_prediction_path = ROOT / recorded_prediction_path
                if prediction_path != recorded_prediction_path.resolve():
                    raise VerifyError("optional prediction path differs from the build receipt")
                prediction_doc = json.loads(prediction_path.read_text(encoding="utf-8"))
                if not isinstance(prediction_doc, dict):
                    raise VerifyError("optional prediction must be a JSON object")
                prediction_doc["sha256"] = sha256(prediction_path)
                if receipt.get("prediction_sha256") != prediction_doc["sha256"]:
                    raise VerifyError("optional prediction digest does not match the build receipt")
            except (OSError, json.JSONDecodeError, VerifyError, TypeError, ValueError) as exc:
                prediction_doc = None
                prediction_error = str(exc)
        if receipt.get("schema") != "t64_rdram_stock_build_receipt_v1":
            raise VerifyError("unsupported build receipt schema")
        if receipt.get("dirty_sources") is not False:
            raise VerifyError("physical capture verification requires a clean committed build")
        rom_path = Path(receipt["rom"])
        if not rom_path.is_absolute():
            rom_path = build_dir / rom_path
        rom_path = _require_private_path(rom_path, "stock ROM")
        if (not rom_path.is_file() or sha256(rom_path) != receipt.get("rom_sha256") or
                rom_path.stat().st_size != int(receipt.get("rom_bytes", -1))):
            raise VerifyError("build receipt ROM path/hash does not verify")
        pi_path = build_dir / "stock_pi.bin"
        if (not pi_path.is_file() or sha256(pi_path) != receipt.get("pi_asset_sha256") or
                pi_path.read_bytes() != payload(PI_ASSET_BYTES)):
            raise VerifyError("build receipt PI payload path/hash/content does not verify")
        if receipt.get("case_list_sha256") != hashlib.sha256(
                json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
            raise VerifyError("build receipt does not match case_list.json")
        run_meta = (json.loads(args.run_meta.read_text(encoding="utf-8"))
                    if args.run_meta else None)
        result = verify(capture_path.read_text(encoding="utf-8", errors="replace"), receipt, case_list,
                        prediction_doc, run_meta=run_meta, run_meta_path=args.run_meta,
                        capture_path=capture_path, receipt_path=receipt_path,
                        prediction_error=prediction_error)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "verified", "evidence_class": result["evidence_class"],
                          "case_count": len(result["cases"]), "capture_crc32": result["capture_crc32"],
                          "prediction_comparison": result["prediction_comparison"]["status"],
                          "summary": str(output_path)}, indent=2))
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
