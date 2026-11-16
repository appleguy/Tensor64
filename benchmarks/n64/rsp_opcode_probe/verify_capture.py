#!/usr/bin/env python3
"""HOST: strict, offline-only integrity verification for RSP opcode conformance probe."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import zlib

TOKEN = "T64RSPOP,"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX32 = re.compile(r"[0-9a-f]{32}\Z")
HEX8 = re.compile(r"[0-9a-f]{8}\Z")
HEX4 = re.compile(r"[0-9a-f]{4}\Z")
MAX_TICKS = 10000000


class VerifyError(ValueError):
    pass


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def integer(row, key, *, base=10, maximum=0xFFFFFFFF):
    s = row.get(key, "")
    pattern = r"[0-9]+" if base == 10 else r"[0-9a-f]+"
    if not re.fullmatch(pattern, s):
        raise VerifyError("invalid/missing integer " + key)
    value = int(s, base)
    if value > maximum:
        raise VerifyError("out-of-range integer " + key)
    return value


def shift(state):
    for direction, bits in (("left", 13), ("right", 17), ("left", 5)):
        state ^= ((state << bits) if direction == "left" else (state >> bits)) & 0xFFFFFFFF
    return state


def expected_order(count, rep, seed):
    order = list(range(count))
    state = (seed ^ ((rep + 1) * 0x9E3779B9)) & 0xFFFFFFFF
    for pos in reversed(range(1, count)):
        state = shift(state)
        other = state % (pos + 1)
        order[pos], order[other] = order[other], order[pos]
    return order


def expected_roles(case_id, rep, seed):
    null_first = shift(seed ^ (case_id * 0x45D9F3B & 0xFFFFFFFF) ^ rep) & 1
    return ["null", "case"] if null_first else ["case", "null"]


def fields(line):
    parts = line.split(",")
    kind, values = parts[1], {}
    for item in parts[2:]:
        if item.count("=") != 1:
            raise VerifyError("malformed field")
        key, value = item.split("=")
        if not key or not value or key in values:
            raise VerifyError("duplicate/empty field")
        values[key] = value
    return kind, values


def exact_keys(row, keys):
    if set(row) != set(keys.split()):
        raise VerifyError("unexpected/missing record fields")


def validate_contract(manifest, receipt):
    if manifest.get("schema") != "t64_rsp_opcode_cases_v1":
        raise VerifyError("case schema")
    if receipt.get("schema") != "t64_rsp_opcode_build_receipt_v1":
        raise VerifyError("receipt schema")
    for name in ("rom_sha256", "elf_sha256", "case_list_sha256"):
        if not HEX64.fullmatch(receipt.get(name, "")):
            raise VerifyError("missing/malformed receipt " + name)
    if not HEX40.fullmatch(receipt.get("source_commit", "")):
        raise VerifyError("missing/malformed receipt source_commit")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", receipt.get("build_id", "")):
        raise VerifyError("receipt build id")
    if canonical_hash(manifest) != receipt["case_list_sha256"]:
        raise VerifyError("case-list binding")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise VerifyError("no cases")
    reps, seed = manifest.get("reps"), manifest.get("seed")
    if type(reps) is not int or reps < 7 or reps > 100:
        raise VerifyError("repetition contract")
    if type(seed) is not int or not 0 < seed < 2**32:
        raise VerifyError("seed contract")
    if manifest.get("rom") != "t64_rsp_opcode_probe_v1" or manifest.get("imem_bytes") != 4096 or manifest.get("dmem_bytes") != 4096:
        raise VerifyError("memory/ROM contract")
    names = []
    for i, c in enumerate(cases):
        if c.get("id") != i or not re.fullmatch(r"[a-z0-9_]+", c.get("name", "")):
            raise VerifyError("case identity")
        names.append(c["name"])
        if type(c.get("retired_words")) is not int or not 1 <= c["retired_words"] <= 10000:
            raise VerifyError("retired contract")
        if type(c.get("oracle_known")) is not bool:
            raise VerifyError("oracle_known contract")
        if set(c.get("roles", {})) != {"case", "null"}:
            raise VerifyError("case roles")
        for role in c["roles"].values():
            if not HEX64.fullmatch(role.get("imem_sha256", "")) or not HEX64.fullmatch(role.get("output_sha256", "")):
                raise VerifyError("case image/output binding")
            if not HEX8.fullmatch(role.get("output_fnv1a32", "")):
                raise VerifyError("output hash contract")
            for k in ("vd_hex", "acc_h_hex", "acc_m_hex", "acc_l_hex"):
                if not HEX32.fullmatch(role.get(k, "")):
                    raise VerifyError("case state hex contract: " + k)
            for k in ("vco_hex", "vcc_hex", "vce_hex"):
                if not HEX4.fullmatch(role.get(k, "")):
                    raise VerifyError("case flag hex contract: " + k)
            if type(role.get("break_pc")) is not int or not 0 <= role["break_pc"] < 4096 or role["break_pc"] % 4:
                raise VerifyError("break PC contract")
    if len(set(names)) != len(names):
        raise VerifyError("duplicate case name")
    orders = [expected_order(len(cases), r, seed) for r in range(reps)]
    roles = [[expected_roles(i, r, seed) for i in range(len(cases))] for r in range(reps)]
    if manifest.get("orders") != orders or manifest.get("role_orders") != roles:
        raise VerifyError("manifest randomization contract")
    return cases, reps, seed, orders, roles


def verify(text, manifest, receipt):
    cases, reps, seed, orders, roles = validate_contract(manifest, receipt)
    records = []
    for raw in text.splitlines():
        if "T64RSPOP" not in raw:
            continue
        if raw.count(TOKEN) != 1:
            raise VerifyError("malformed/duplicate marker")
        line = raw[raw.index(TOKEN):]
        try:
            line.encode("ascii")
        except UnicodeEncodeError as e:
            raise VerifyError("non-ASCII record") from e
        kind, row = fields(line)
        records.append((kind, row, line + "\n"))
    total_rows = len(cases) * reps * 2
    if len(records) != total_rows + 3:
        raise VerifyError("missing/extra marker or rows")
    if records[0][0] != "START" or records[1][0] != "META" or records[-1][0] != "DONE":
        raise VerifyError("missing/misordered START/META/DONE marker")
    start, meta = records[0][1], records[1][1]
    exact_keys(start, "rom")
    exact_keys(meta, "schema build_id manifest seed cases reps usb vi_control clock interval source")
    if start["rom"] != manifest["rom"] or meta["schema"] != "t64_rsp_opcode_capture_v1":
        raise VerifyError("ROM/schema mismatch")
    if meta["build_id"] != receipt["build_id"] or meta["manifest"] != receipt["case_list_sha256"]:
        raise VerifyError("capture build/manifest binding")
    if integer(meta, "seed", base=16) != seed or integer(meta, "cases") != len(cases) or integer(meta, "reps") != reps:
        raise VerifyError("META case/seed/repetition mismatch")
    if integer(meta, "usb", maximum=1) not in (0, 1) or integer(meta, "vi_control", base=16) != 0:
        raise VerifyError("USB/VI contract")
    if (meta["clock"], meta["interval"], meta["source"]) != ("CP0_Count", "start_to_halt", "UNBOUND"):
        raise VerifyError("clock/interval/provenance contract")

    sample_keys = (
        "seq rep slot case name role order retired start end ticks hash expected "
        "vd acc_h acc_m acc_l vco vcc vce sp_status pc load_ok complete timeout"
    )
    samples = []
    deltas = {c["name"]: [] for c in cases}
    observed = {c["name"]: [] for c in cases}
    idx, crc = 2, 0
    for rep, order in enumerate(orders):
        for slot, case_id in enumerate(order):
            c = cases[case_id]
            pair = {}
            for position, role in enumerate(roles[rep][case_id]):
                kind, row, _ = records[idx]
                if kind != "SAMPLE":
                    raise VerifyError("missing/reordered SAMPLE marker")
                exact_keys(row, sample_keys)
                if (
                    integer(row, "seq"),
                    integer(row, "rep"),
                    integer(row, "slot"),
                    integer(row, "case"),
                    row["name"],
                    row["role"],
                    integer(row, "order"),
                ) != (idx - 2, rep, slot, case_id, c["name"], role, position):
                    raise VerifyError("reordered case/role/sequence rows")
                if integer(row, "retired") != c["retired_words"]:
                    raise VerifyError("retired words mismatch")
                a, b, t = (integer(row, k) for k in ("start", "end", "ticks"))
                if not 0 < t <= MAX_TICKS or ((b - a) & 0xFFFFFFFF) != t:
                    raise VerifyError("raw Count arithmetic/timeout")
                for k in ("vd", "acc_h", "acc_m", "acc_l"):
                    if not HEX32.fullmatch(row[k]):
                        raise VerifyError("malformed vector hex " + k)
                for k in ("vco", "vcc", "vce"):
                    if not HEX4.fullmatch(row[k]):
                        raise VerifyError("malformed flag hex " + k)
                if not HEX8.fullmatch(row["hash"]) or not HEX8.fullmatch(row["expected"]):
                    raise VerifyError("malformed hash hex")

                role_spec = c["roles"][role]
                expected_hash = role_spec["output_fnv1a32"]
                if row["expected"] != expected_hash:
                    raise VerifyError("expected hash field mismatch")
                if role == "null" or c["oracle_known"]:
                    if row["hash"] != expected_hash:
                        raise VerifyError("output hash mismatch")
                    for rk, mk in (
                        ("vd", "vd_hex"),
                        ("acc_h", "acc_h_hex"),
                        ("acc_m", "acc_m_hex"),
                        ("acc_l", "acc_l_hex"),
                        ("vco", "vco_hex"),
                        ("vcc", "vcc_hex"),
                        ("vce", "vce_hex"),
                    ):
                        if row[rk] != role_spec[mk]:
                            raise VerifyError(f"known-oracle {rk} mismatch on {c['name']} ({role})")

                if (integer(row, "load_ok"), integer(row, "complete"), integer(row, "timeout")) != (1, 1, 0):
                    raise VerifyError("load/completion/timeout failure")
                status = integer(row, "sp_status", base=16)
                if status & 3 != 3 or status & 12:
                    raise VerifyError("RSP did not halt/break with idle DMA")
                pc = integer(row, "pc", base=16, maximum=4095)
                bp = role_spec["break_pc"]
                if pc not in (bp, (bp + 4) & 4095):
                    raise VerifyError("halt PC inconsistent with final BREAK")

                if role == "case":
                    observed[c["name"]].append(
                        (row["vd"], row["acc_h"], row["acc_m"], row["acc_l"],
                         row["vco"], row["vcc"], row["vce"], row["hash"])
                    )
                pair[role] = t
                samples.append(dict(row))
                idx += 1
            deltas[c["name"]].append(pair["case"] - pair["null"])

    if idx != len(records) - 1:
        raise VerifyError("trailing records")
    done = records[-1][1]
    exact_keys(done, "status pairs rows crc32")
    if done["status"] != "passed" or integer(done, "pairs") != total_rows // 2 or integer(done, "rows") != total_rows:
        raise VerifyError("guest DONE failed/count mismatch")
    for _, _, line in records[:-1]:
        crc = zlib.crc32(line.encode("ascii"), crc)
    if done["crc32"] != f"{crc:08x}":
        raise VerifyError("stream CRC32 mismatch")

    observed_summary = {}
    for c in cases:
        vals = observed[c["name"]]
        unique_vals = set(vals)
        first = vals[0]
        observed_summary[c["name"]] = dict(
            op=c["op"],
            fn_code=c["fn_code"],
            oracle_known=c["oracle_known"],
            deterministic_across_reps=(len(unique_vals) == 1),
            vd=first[0],
            acc_h=first[1],
            acc_m=first[2],
            acc_l=first[3],
            vco=first[4],
            vcc=first[5],
            vce=first[6],
            hash=first[7],
        )

    return dict(
        schema="t64_rsp_opcode_offline_verification_v1",
        evidence_class="HOST",
        status="passed",
        runtime_provenance="UNBOUND; runner must bind private capture and ROM readback before any PHYS claim",
        build_id=receipt["build_id"],
        rom_sha256=receipt["rom_sha256"],
        cases=len(cases),
        repetitions=reps,
        sample_rows=total_rows,
        stream_crc32=f"{crc:08x}",
        raw_rows=samples,
        observed_states=observed_summary,
        paired_count_deltas=deltas,
        median_paired_count_deltas={k: statistics.median(v) for k, v in deltas.items()},
        limits="Integrity/ordering/capture-state verification only; not physical timing certification until run on console.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--case-list", type=Path, required=True)
    p.add_argument("--build-receipt", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    try:
        result = verify(
            args.log.read_text(errors="strict"),
            json.loads(args.case_list.read_text()),
            json.loads(args.build_receipt.read_text()),
        )
    except (VerifyError, ValueError) as e:
        raise SystemExit("HOST: REJECTED: " + str(e))
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as f:
            f.write(payload)
    else:
        print(payload, end="")
