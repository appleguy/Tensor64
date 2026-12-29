"""Run the pinned original Q8 host through natural STOP using the shared guest."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path
import shlex
import subprocess


def plans(host):
    from codesign.tick_e2e import joint_guest as guest, joint_residency as residency
    from codesign.tick_e2e.inventory import Quantity
    from codesign.tick_e2e.joint_ring import Ring
    from joint_v8 import grant, workload

    # Schedule the maximum extent per fragment. Binding can shorten a fragment,
    # or relocate its aligned source, without changing grant or dependency order.
    # These are synthetic host service weights, with no physical timing claim.
    lane = 65536
    cart = grant([(lane, 2 * lane), (3 * lane, 4 * lane)])
    def price(n):
        return Quantity(n, "cp0_tick", "model", "bounded Q8 host callback ordering")

    result = {}
    for rams in (1, 2):
        for count in (1, 2):
            key = f"q8_{rams}_{count}"
            ram = grant([(i * lane, (i + 1) * lane) for i in range(rams)])
            requests = []
            for i in range(count):
                band = residency.Band(f"fragment{i}", host.MODEL_BLOB, 0, None, "native_read",
                                      i, i * lane, i * lane // 512, lane // 512, lane, lane)
                requests.append(residency.Request(band.id, band, "route", (f"use{i}",),
                                                  price(1), price(lane), price(1)))
            wave = guest.Wave(workload(key, requests, {f"use{i}": price(lane) for i in range(count)}, {}),
                              tuple(requests), {"cart": cart, "rdram": ram}, (),
                              residency.Policy(mode="fixed"),
                              frozenset(r.id for r in requests[1:]) if rams == 2 else frozenset(),
                              {r.id: price(1) for r in requests},
                              ring=Ring((0, 5 * lane), (5 * lane, 5 * lane + 128),
                                        32, 8, count, 1, 1, 1, 0, True, split_pi=True))
            selected, _, _ = guest.plan(wave, refine=False)
            rows = guest.emit(wave, selected)
            traffic = selected.traffic
            if (traffic.sd_calls, traffic.pi_calls, traffic.sd_bytes, traffic.pi_bytes,
                selected.next_carry) != (count, count, count * lane, count * lane, ()):
                raise ValueError("unexpected template transfer or final carry")
            result[rams, count] = rows
    return result


OPCODE = {name: i for i, name in enumerate(
    ("SD_ISSUE", "SD_READY", "PI_ISSUE", "PI_JOIN_RESTORE", "USE", "RELEASE"), 1)}
PROMPTS = {"sky": ("tb_prompt", "TB_PROMPT_COUNT"),
           "mirror": ("tb_mirror", "TB_MIRROR_COUNT")}


def source(host, streams, prompt):
    from codesign.tick_e2e.joint_guest import array

    here = Path(__file__).resolve().parent
    tables = "\n".join(array(f"q8_{rams}_{count}", rows)
                      for (rams, count), rows in streams.items())
    entry = (here / "q8_session_runtime.inc").read_text().replace("/* Q8_SESSION_ACTIONS */", tables)
    tokens, count = PROMPTS[prompt]
    entry = entry.replace("Q8_PROMPT_TOKENS", tokens).replace("Q8_PROMPT_COUNT", count)
    binding = "#define Q8_SESSION 1\n#define Q8_Q_SKIP 0\n"
    return host.translation_unit(binding, "", "", entry, "#define JG_ROLLING_SD\n")


def fragments(offset, size, file_bytes):
    """Independent sector arithmetic for the receipt, including the EOF tail."""
    start = offset // 512 * 512
    finish = (offset + size + 511) // 512 * 512
    ranges = []
    for first in range(start, finish, 65536):
        last = min(finish, first + 65536)
        ranges.append((last - first, min(last, file_bytes) - first))
    return ranges


def native_limits(host, prompt):
    body = host.native("tinybrain.c")
    layers, experts, selected, context, vocab = (
        int(re.search(rf"\b{name}[ \t=]+(\d+)\b", body)[1])
        for name in ("LAYERS", "EXPERTS", "SELECTED", "TB_CONTEXT", "TB_VOCAB"))
    tokens, _ = PROMPTS[prompt]
    prompt_ids = re.search(rf"\b{tokens}\[\] = \{{([^}}]+)\}}", host.native("prompts.h"))[1]
    return layers, experts, selected, context, vocab, len(re.findall(r"\d+", prompt_ids))


def verify(trace, streams, file_bytes, prompt, limits):
    layers, experts, selected, context, vocab, prompt_count = limits
    arms = {}
    arm = None
    fault = False
    for line in trace.splitlines():
        tag, *parts = line.split(",")
        if tag in {"HOSTELF", "HOSTFRAME"}:
            continue
        if tag == "ARM":
            name, = parts
            if name in arms or (arm and arm["end"] is None):
                raise ValueError("unexpected arm boundary")
            arm = arms[name] = dict(reads=[], routes=[], decisions=[], pieces=[], order=[], totals=Counter(), end=None)
            continue
        if tag == "FAULT":
            if tuple(arms) != ("direct", "one", "two") or arm["end"] is None or fault or parts != ["join_sticky", "final_release_required"]:
                raise ValueError("missing fault protections")
            fault = True
            continue
        if arm is None or arm["end"] is not None:
            raise ValueError("receipt outside a live arm")
        arm["order"].append(tag)
        if tag == "READ":
            offset, size = map(int, parts[:2])
            if not 0 <= offset < offset + size <= file_bytes:
                raise ValueError("read outside GGUF")
            arm["reads"].append((offset, size))
            arm["totals"].update(reads=1, logical=size)
            if name == "direct":
                if len(parts) != 2:
                    raise ValueError("direct read unexpectedly staged")
                continue
            extent = fragments(offset, size, file_bytes)
            count = len(extent)
            rams = 1 if name == "one" else 2
            actions = streams[rams, count]
            op_trace = "".join(f"{OPCODE[op]:x}{i:x}{cart:x}{ram:x}" for i, op, cart, ram in actions)
            padded = sum(n for n, _ in extent)
            actual = sum(n for _, n in extent)
            if parts[2:] != [op_trace, str(padded), str(actual), str(padded), str(size)]:
                raise ValueError(f"{name} read {len(arm['reads'])} does not match generated transfers")
            arm["totals"].update(sd=count, sd_bytes=padded, file_bytes=actual,
                                 pi=count, pi_bytes=padded, use=count, use_bytes=size,
                                 release=count, second=sum(op == "PI_ISSUE" and ram == 1
                                                           for _, op, _, ram in actions))
        elif tag == "ROUTE":
            pos, layer, *ids = map(int, parts)
            if len(ids) != selected or len(set(ids)) != selected or any(not 0 <= i < experts for i in ids):
                raise ValueError("invalid ordered route")
            arm["routes"].append((pos, layer, *ids))
        elif tag == "TOKEN":
            step, token = map(int, parts)
            if step != len(arm["decisions"]) or not 0 <= token < vocab:
                raise ValueError("invalid prediction")
            arm["decisions"].append(token)
        elif tag == "PIECE":
            step, piece = parts
            if int(step) != len(arm["pieces"]) or int(step)+1 != len(arm["decisions"]):
                raise ValueError("piece does not match its decision")
            arm["pieces"].append(bytes.fromhex(piece))
        elif tag == "END":
            arm["end"] = list(map(int, parts))
        else:
            raise ValueError(f"unexpected receipt {tag}")
    if tuple(arms) != ("direct", "one", "two") or not fault:
        raise ValueError("incomplete direct and guest comparison")
    direct = arms["direct"]
    ids = direct["decisions"]
    if (not ids or len(ids) > context - prompt_count or ids[-1] not in (1, 7)
            or any(i in (1, 7) for i in ids[:-1]) or len(direct["pieces"]) != len(ids)-1):
        raise ValueError("the decoder did not reach natural STOP")
    expected_routes = {(pos, layer) for pos in range(prompt_count + len(ids)-1) for layer in range(layers)}
    observed_routes = [row[:2] for row in direct["routes"]]
    if len(observed_routes) != len(expected_routes) or set(observed_routes) != expected_routes:
        raise ValueError("the direct reader did not cover every layer and position")
    counters = ("reads", "logical", "sd", "sd_bytes", "file_bytes", "pi", "pi_bytes",
                "use", "use_bytes", "release", "second")
    for name, observed in arms.items():
        for key in ("reads", "routes", "decisions", "pieces", "order"):
            if observed[key] != direct[key]:
                raise ValueError(f"{name} differs from the direct reader in {key}")
        if observed["end"] != [*map(observed["totals"].__getitem__, counters), 0]:
            raise ValueError(f"{name} totals or final ownership differ")
    if not arms["two"]["totals"]["second"] or arms["one"]["totals"]["second"]:
        raise ValueError("did not exercise the two-grant landing")
    return dict(prompt=prompt, prompt_tokens=prompt_count, tokens=ids,
                route_rows=len(observed_routes), answer=b"".join(direct["pieces"]).decode("utf-8", "replace"),
                arms={name: dict(arm["totals"]) for name, arm in arms.items()})


def main(host, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--prompt", choices=PROMPTS, default="sky")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    streams = plans(host)
    if not args.verify_only:
        command = "python3 -c " + shlex.quote(host.FLUX) + " " + shlex.quote(host.MODEL)
        with args.log.open("x") as log:
            subprocess.run(["fleet-ssh", "-C", "/mnt/d/t64", "flux", command],
                           input=source(host, streams, args.prompt), stdout=log, text=True, check=True)
    limits = native_limits(host, args.prompt)
    print(json.dumps(verify(args.log.read_text(), streams, host.MODEL_BYTES, args.prompt, limits), indent=2))


# Author · v6-q8-host · Codex GPT-6 · 01a2c2ee-be82-79f0-8a3d-2d08f7258979 · trial-r79.1
