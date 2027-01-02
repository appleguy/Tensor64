"""Capture workload inputs, freeze event forecasts, then score console logs.

The capture uses an existing instrumented Ares build as a source of executed
addresses and in-cache CPU time. Console score rows enter only the score step.
"""
import argparse
import csv
import gzip
from itertools import product
import json
import os
from pathlib import Path
import selectors
import struct
import subprocess
from time import monotonic

from event_cpu_timing import LinkedCode, retime

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "event-probes.json").read_text())
COUNT_PS = 64_000 / 3
MASTER = 16_000 / 3
RSP_CLOCK = 16_000


def decode(raw, entry_pc, return_pc):
    rows = struct.iter_unpack("<8I", raw)
    initial, events = [], []
    tags = {"I": {}, "D": {}}
    extra, begin, last_ps = 0, None, 0
    timing = {"i_refills": 0, "d_refills": 0, "writebacks": 0}
    for kind, pc, index, address, size, flags, _, tick in rows:
        kind = chr(kind)
        if kind == "B":
            if pc != entry_pc or address != return_pc:
                raise ValueError(f"unexpected call entry/return: {pc:x}/{address:x}")
            begin = tick
            continue
        if kind in tags:
            index *= size
            tags[kind][index // size] = (address, bool(flags))
            initial.append(dict(op="fetch" if kind == "I" else "write" if flags else "read",
                                index_address=index, address=address))
            continue
        if kind == "E":
            elapsed = (tick - begin) & 0xFFFFFFFF
            return {"events": events, "prepare": initial, "in_cache_ps": round((elapsed - extra) * MASTER),
                    "ares_removed": timing, "ares_ticks": elapsed}
        if kind not in "FRW":
            if kind == "C":
                raise ValueError("CPU window uses an explicit CACHE instruction")
            continue
        width = 32 if kind == "F" else 16
        cache = tags["I" if kind == "F" else "D"]
        aligned = address & -width
        slot = index // width % 512
        old = cache.get(slot)
        miss = old is None or old[0] != aligned
        if not flags or address >= 0x800000:
            raise ValueError(f"uncached/outside RDRAM at {pc:x}")
        op = {"F": "fetch", "R": "read", "W": "write"}[kind]
        event = dict(op=op, index_address=index & 0x3FFF, address=address, bytes=size)
        cache[slot] = aligned, kind == "W" or (not miss and old[1])
        now_ps = round((((tick - begin) & 0xFFFFFFFF) - extra) * MASTER)
        if now_ps < last_ps:
            raise ValueError(f"Ares timing removal moved backwards at {pc:x}")
        event["before_ps"] = now_ps - last_ps
        events.append(event)
        last_ps = now_ps
        if miss and kind == "F":
            extra += 96
            timing["i_refills"] += 1
        if miss and kind != "F":
            extra += 78  # 40-cycle fill minus the one cycle for a D hit.
            timing["d_refills"] += 1
            if old and old[1]:
                extra += 80
                timing["writebacks"] += 1
    raise ValueError("trace did not reach the linked return")


def trace_call(binary, rom, gate, entry):
    reader, writer = os.pipe()
    with os.fdopen(reader,"rb",buffering=0) as stream, os.fdopen(writer,"wb",buffering=0) as sink:
        env = os.environ | {"T64_CACHE_SPEC": f"{gate}:{entry}:700000",
                            "T64_CACHE_TRACE": f"/dev/fd/{writer}"}
        with subprocess.Popen([binary, str(rom), "30"], env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              pass_fds=(writer,)) as run, selectors.DefaultSelector() as ready:
            sink.close()
            ready.register(stream,selectors.EVENT_READ)
            deadline = monotonic() + 12
            raw = bytearray()
            try:
                while remaining := deadline - monotonic():
                    if remaining < 0 or not ready.select(remaining):
                        raise ValueError("Ares trace deadline elapsed")
                    chunk = stream.read(65536)
                    if not chunk:
                        return raw
                    raw.extend(chunk)
                    if len(raw) % 32 == 0 and raw[-32:-28] in (b"E\0\0\0", b"!\0\0\0"):
                        return raw
            finally:
                if run.poll() is None:
                    run.terminate()
    raise ValueError("Ares trace deadline elapsed")


def capture(args):
    out = Path(args.output)
    traces = []
    for probe, p in MANIFEST.items():
        rom = Path(args.probes) / f"probe-{probe}" / f"probe{probe}.z64"
        for name, a, b, gate, entry in p["cases"]:
            # Each capture is a short, solo functional replay of an existing ROM.
            # Discard emulator result rows so they cannot enter the forecast.
            try:
                raw = trace_call(args.ares, rom, gate, entry)
                trace = decode(raw, int(entry, 16), int(p["end_pc"], 16))
            except ValueError as error:
                raise ValueError(f"{probe} {name} {a} {b}: {error}") from error
            traces.append(dict(probe=probe, name=name, a=a, b=b, **trace))
    with gzip.open(out, "wt") as file:
        json.dump(traces, file, separators=(",", ":"))


def loads(probe, rsp_bank, step, pi_bank, pause, *, rsp_turn_bytes):
    def placed(base, bank):
        return 0xA0000 + bank * 0x100000 if bank else base

    p = MANIFEST[probe]
    if rsp_bank >= 0:
        # Descriptor gap from the reader/walker instruction sequences.
        gap = (10 + 4 * pause) * RSP_CLOCK
        base = placed(p["source"], rsp_bank)
        yield {"agent": "rsp", "id": "sp", "burst_bytes": rsp_turn_bytes, "transfers": [
            {"address": base + (i * step) % 65536, "bytes": 2048,
             "direction": "read", "before_ps": 0 if i == 0 else gap}
            for i in range(1024)
        ]}
    if pi_bank >= 0:
        # DOM1 fast {LAT=40, PWD=0, PGS=15, RLS=0} gives 2 RCP clocks per
        # halfword during a page. Two staging bursts allow production and
        # landing to overlap. Exact launch slip and fast pauses are unknown.
        yield {"agent": "pi", "id": "cart", "burst_bytes": 128, "staging_bursts": 2,
               "source_ps_per_byte": RSP_CLOCK, "transfers": [
                   {"address": placed(p["landing"], pi_bank), "bytes": p["cart_bytes"],
                    "direction": "write"}
               ]}


def forecast(args):
    with gzip.open(args.traces, "rt") as file:
        traces = json.load(file)
    machine = json.loads((HERE / "event-console.json").read_text())
    burst = args.rsp_turn_bytes
    if args.probe9:
        profile = read_probe9_profile()
        machine["detail"]["rdram"]["rsp_timing"] = profile["rsp_timing"]
        machine["cache"]["read_return"] = profile["read_return_ps"]
        burst = 128
    with Path(args.output).open("w") as output, subprocess.Popen(
            [args.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as board:
        keys = ("probe", "name", "a", "b", "heat", "load", "model_ticks", "in_cache_ticks",
                "i_refills", "d_refills", "writebacks", "cpu_bus_wait_ps")
        csv_out = csv.DictWriter(output, fieldnames=keys, lineterminator="\n")
        csv_out.writeheader()
        for trace in traces:
            test = {key: trace[key] for key in ("probe", "name", "a", "b")}
            cpu = {"agent": "cpu", "id": "cpu", "events": trace["events"], "in_cache_ps": trace["in_cache_ps"]}
            for heat, (label, *setup) in product(("cold", "warm"), MANIFEST[trace["probe"]]["loads"]):
                initial = trace["prepare"]
                if heat == "warm":
                    initial = [*initial, *trace["events"]]
                background = loads(trace["probe"], *setup, rsp_turn_bytes=burst)
                work = {"jobs": [cpu, *background], "prepare": initial}
                board.stdin.write(json.dumps({"work": work, "machine": machine}, separators=(",", ":")) + "\n")
                board.stdin.flush()
                # SystemC may print informational lines on stdout.
                result = next((json.loads(line) for line in board.stdout if line.startswith("{")), None)
                if result is None:
                    raise RuntimeError(f"memory runner did not return {test}, {heat}, {label}")
                row = result["cpu"]
                for background in ("sp", "cart"):
                    if background in result and result[background]["end_ps"] < row["end_ps"]:
                        raise ValueError(f"{background} stopped early for {test}, {heat}, {label}")
                csv_out.writerow(test | {"heat": heat, "load": label,
                    "model_ticks": round((row["end_ps"] - row["start_ps"]) / COUNT_PS, 3),
                    "in_cache_ticks": round(trace["in_cache_ps"] / COUNT_PS, 3),
                    "cpu_bus_wait_ps": row["bus_wait_ps"],
                    **{key: row[key] for key in ("i_refills", "d_refills", "writebacks")}})
        board.stdin.close()
        if board.wait():
            raise RuntimeError("memory runner failed")


def read_probe9_profile():
    return json.loads((HERE / "event-console-9.json").read_text())


def retime_traces(args):
    profile = read_probe9_profile()
    with gzip.open(args.traces, "rt") as file:
        traces = json.load(file)
    code = {probe: LinkedCode(Path(args.probes) / f"probe-{probe}" / "build" / f"probe{probe}.elf")
            for probe in MANIFEST}
    retimed = [retime(trace, code[trace["probe"]], profile["zero_ranges"][trace["probe"]])
               for trace in traces]
    with gzip.open(args.output, "wt") as file:
        json.dump(retimed, file, separators=(",", ":"))


def read_console(probe, filename):
    measured = {}
    marker = f"CPU{probe},"
    with Path(filename).open(errors="replace") as log:
        for line in log:
            if marker not in line:
                continue
            fields = line.split(marker, 1)[1].strip().split(",")
            if fields[0] == "BAD":
                raise ValueError(f"invalid probe {probe} row: {fields}")
            if fields[0] == "PART":
                _, name, a, b, load, heat, _, low, ticks, high, *_ = fields
                key = probe, name, a, b, heat, load
                if key in measured:
                    raise ValueError(f"duplicate measured row: {key}")
                measured[key] = int(ticks), int(low), int(high)
    return measured


def score(args):
    measured = read_console("7", args.probe7) | read_console("8", args.probe8)
    key_fields = ("probe", "name", "a", "b", "heat", "load")
    with Path(args.forecast).open() as file:
        forecast_rows = list(csv.DictReader(file))
    keys = tuple(forecast_rows[0]) + ("console_ticks", "console_low", "console_high", "error_pct")
    with Path(args.output).open("w") as out:
        writer = csv.DictWriter(out, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in forecast_rows:
            observed = measured.pop(tuple(row[field] for field in key_fields), None)
            if observed:
                ticks, low, high = observed
                row |= dict(console_ticks=ticks, console_low=low, console_high=high,
                            error_pct=f"{100 * (float(row['model_ticks']) / ticks - 1):+.2f}")
            writer.writerow(row)
    if measured:
        raise ValueError(f"console rows missing forecasts: {sorted(measured)}")


def split_scores(probe, forecast_rows, comparison_rows, measured):
    identity = ("probe", "name", "a", "b", "heat", "load")

    def index(rows):
        selected = [row for row in rows if row["probe"] == probe]
        indexed = {tuple(row[field] for field in identity): row for row in selected}
        if len(indexed) != len(selected):
            raise ValueError("duplicate forecast row")
        return indexed

    primary, comparison = index(forecast_rows), index(comparison_rows)
    if not primary or primary.keys() != comparison.keys() or measured.keys() - primary.keys():
        raise ValueError(f"forecast or console row mismatch for probe {probe}")
    for key, row in primary.items():
        control = (*key[:-1], "alone")
        quiet = float(primary[control]["model_ticks"])
        if quiet != float(comparison[control]["model_ticks"]):
            raise ValueError(f"RSP turn changed the quiet control: {control}")
        added_128 = float(row["model_ticks"]) - quiet
        added_256 = float(comparison[key]["model_ticks"]) - quiet
        result = {field: row[field] for field in identity}
        result.update(ares_in_cache_ticks=row["in_cache_ticks"], model_quiet_ticks=quiet,
                      i_refills=row["i_refills"], d_refills=row["d_refills"], writebacks=row["writebacks"],
                      model_added_128_ticks=round(added_128, 3), model_added_256_ticks=round(added_256, 3))
        if key in measured:
            ticks, low, high = measured[key]
            console_quiet = measured[control][0]
            console_added = ticks - console_quiet
            result.update(console_ticks=ticks, console_low=low, console_high=high,
                          console_quiet_ticks=console_quiet, console_added_ticks=console_added,
                          quiet_error_pct=round(100 * (quiet - console_quiet) / console_quiet, 4),
                          added_error_128_pp=round(100 * (added_128 - console_added) / console_quiet, 4),
                          added_error_256_pp=round(100 * (added_256 - console_added) / console_quiet, 4))
        yield result


def score_one(args):
    score_split(args, single=True)


def score_split(args, *, single=False):
    measured = read_console(args.probe, args.console)
    primary_path = args.forecast if single else args.forecast_128
    with Path(primary_path).open() as first:
        primary = list(csv.DictReader(first))
    comparison = primary
    if not single:
        with Path(args.forecast_256).open() as second:
            comparison = list(csv.DictReader(second))
    rows = list(split_scores(args.probe, primary, comparison, measured))
    expected = sum(args.probe == "7" or row["heat"] == "cold" for row in rows)
    if len(measured) != expected:
        raise ValueError(f"expected {expected} console rows for probe {args.probe}, got {len(measured)}")
    if single:
        rows = [{key.replace("_128", ""): value for key, value in row.items() if "_256" not in key}
                for row in rows]
    keys = tuple(dict.fromkeys(key for row in rows for key in row))
    with Path(args.output).open("w") as output:
        writer = csv.DictWriter(output, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, options, command in (
            ("capture", ("ares", "probes", "output"), capture),
            ("retime-traces", ("probes", "traces", "output"), retime_traces),
            ("forecast", ("binary", "traces", "output"), forecast),
            ("score", ("forecast", "probe7", "probe8", "output"), score),
            ("score-one", ("probe", "forecast", "console", "output"), score_one),
            ("score-split", ("probe", "forecast_128", "forecast_256", "console", "output"), score_split)):
        sub = commands.add_parser(name)
        for opt in options:
            sub.add_argument(opt, **({"choices": ("7", "8")} if opt == "probe" else {}))
        if name == "forecast":
            rule = sub.add_mutually_exclusive_group()
            rule.add_argument("--rsp-turn-bytes", type=int, choices=(128, 256), default=256)
            rule.add_argument("--probe9", action="store_true")
        sub.set_defaults(command=command)
    args = parser.parse_args()
    args.command(args)
