"""Validate the sealed .384 TBAQ USB or Ares receipt."""
import argparse
import json
from pathlib import Path
import re

BUILD = "28d004f5"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(text, mode, build=BUILD):
    if mode not in ("usb", "fallback") or not re.fullmatch(r"[0-9a-f]{8}", build):
        raise ValueError("invalid expected identity")
    rows = iter(re.findall(r"TBAQ,[^\r\n]*", text))

    def take(name, fields):
        line = next(rows, "")
        bits = line.split(",")
        terms = [value.partition("=") for value in bits[2:]]
        require(bits[:2] == ["TBAQ", name] and
                [key for key, _, _ in terms] == fields.split() and
                all(sep and value for _, sep, value in terms),
                f"expected {name} {fields}; got {line!r}")
        return {key: value for key, _, value in terms}

    def numbers(row, keys):
        values = []
        for key in keys.split():
            value = row[key]
            require(re.fullmatch(r"[0-9]{1,10}", value) is not None and int(value) < 2**32,
                    f"invalid uint32 {key}={value!r}")
            values.append(int(value))
        return values

    require(take("HOST", "mode build") == {"mode": mode, "build": build}, "wrong HOST identity")
    plan = take("PLAN", "rows batch imem upload order")
    require(numbers(plan, "rows batch imem") == [64, 4, 264] and plan["order"] == "crrc" and
            numbers(plan, "upload")[0] > 0, "wrong PLAN")
    cases = []
    raw_rows = []

    def case(cols, fixture, mirror, arm):
        row = take("CASE", "cols fixture mirror arm start end prep setup w sp ret fold fp_bad guard")
        require(numbers(row, "cols fixture mirror") == [cols, fixture, mirror] and
                row["arm"] == arm, "case identity/order")
        start, end, prep, setup, weight, service, returned, fold, fp_bad, guard = numbers(
            row, "start end prep setup w sp ret fold fp_bad guard")
        elapsed = (end - start) % 2**32
        require(0 < elapsed < 2**31 and 0 < prep <= elapsed and not fp_bad and not guard,
                "invalid timing or failed case oracle")
        components = [setup, weight, service, returned, fold]
        require(all(x > 0 for x in components) if arm == "r" else not any(components),
                "incompatible arm components")
        require(prep + sum(components) <= elapsed, "component ticks exceed case wall")
        cases.append(dict(cols=cols, fixture=fixture, mirror=mirror, arm=arm,
                          count=elapsed, start=start, end=end, prep=prep, setup=setup,
                          w=weight, sp=service, ret=returned, fold=fold))

    for cols in (512, 768):
        for fixture in range(3):
            case(cols, fixture, 0, "c")
            case(cols, fixture, 0, "r")
            raw = take("RAW", "cols fixture groups bad")
            groups = 64 * cols // 32
            require(numbers(raw, "cols fixture groups bad") == [cols, fixture, groups, 0], "raw oracle")
            raw_rows.append(dict(cols=cols, fixture=fixture, groups=groups))
            case(cols, fixture, 1, "r")
            case(cols, fixture, 1, "c")
    require(numbers(take("END", "cases bad"), "cases bad") == [24, 0], "bad END")
    idle = take("IDLE", "sp idle bad")
    require(re.fullmatch(r"0x[0-9a-f]{8}", idle["sp"]) is not None, "bad SP status encoding")
    sp = int(idle["sp"], 16)
    require(numbers(idle, "idle bad") == [1, 0] and sp & 1 and not sp & 0xc, "SP is not idle")
    require(next(rows, None) is None, "unexpected extra TBAQ row")
    return dict(mode=mode, build=build, imem_upload_count=numbers(plan, "upload")[0],
                cases=cases, raw=raw_rows, sp_status=sp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("usb", "fallback"), required=True)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        result = validate(args.log.read_text(errors="replace"), args.mode)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
