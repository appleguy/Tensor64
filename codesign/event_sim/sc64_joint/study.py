"""Reconcile paired Image C cycle logs and prepare the shared console MLflow inputs."""
import argparse
import json
from pathlib import Path
import subprocess

try:
    from .run import matrix, read_log
except ImportError:  # direct script
    from run import matrix, read_log

CLOCK = 100_000_000
FIELDS = {"CONFIG", "SLICE", "PI", "SD", "TAIL", "WAIT", "PINS", "DEBT", "BIN"}
STD = ("both64", "both5", "shift", "same", "offset")


def decode(text):
    result, windows = {}, []
    for line in text.splitlines():
        tag, *fields = line.split(",")
        if tag not in FIELDS:
            continue
        values = {k: int(v) for k, v in (field.split("=") for field in fields)}
        if tag == "BIN":
            windows.append(values)
        elif tag.lower() in result:
            raise ValueError(f"duplicate {tag}")
        else:
            result[tag.lower()] = values
    conf, p, s, w, pins, sl, tail = (result[k] for k in ("config", "pi", "sd", "wait", "pins", "slice", "tail"))
    pi, sd = bool(conf["mode"] & 1), bool(conf["mode"] & 2)
    if p["words"] != 327680*pi or s["rx"] != 262144*sd or 2*s["writes"] != s["rx"]:
        raise ValueError("missing payload")
    if s["writes"] != pins["visits"]*(16 if conf["group32"] else 8):
        raise ValueError("wrong burst length")
    if pins["violations"] or pins["addr_bad"] or pins["sd_bad"] or "MODEL fifo overflow" in text:
        raise ValueError("memory, address, data or FIFO error")
    if w["demand"] != sum(w[k] for k in ("grant", "refresh", "pi_guard", "row", "memory", "other")):
        raise ValueError("non-exclusive arbitration counts")
    if any(tail[f"tail{i}"] != tail[f"commit{i}"]-tail[f"rx{i}"] for i in (0, 1)):
        raise ValueError("invalid write-drain timing")
    valid = "JOINT_OK" in text
    wrong = p["bad"] or p["missing_oe"] or p["empty"]
    if bool(wrong) == valid or (not valid and "joint data mismatch" not in text):
        raise ValueError("unexpected failure or incomplete log")
    if sl["ticks"] != conf["hi"]-conf["lo"]:
        raise ValueError("wrong common window")
    if windows:
        debt = 0
        if [b["id"] for b in windows] != list(range(17)):
            raise ValueError("incomplete adjacent bins")
        for b in windows:
            debt += b["rx"] - b["commit"]
            if debt != b["ending"] or not 0 <= debt <= b["peak"] <= result["debt"]["peak"]:
                raise ValueError("backlog conservation error")
        for field, raw in (("pi_bytes", "pi"), ("sd_bytes", "commit"), ("rx_bytes", "rx")):
            if sl[field] != sum(b[raw] for b in windows[1:8]):
                raise ValueError("interior does not close")
        result["bins"] = windows
    rate = CLOCK/1e6/sl["ticks"]
    result["valid"] = valid
    # Never use the commanded PI rate as a delivered service for failed samples.
    if valid:
        result["rates_MBps"] = {
            "pi": sl["pi_bytes"]*rate, "sd": sl["sd_bytes"]*rate,
            "pi_requests": p["words"]*2e6/p["span_ps"] if pi else None,
            "sd_to_head": s["rx"]*CLOCK/1e6/s["head"] if sd else None,
        }
    if not pi:
        p["min_available"] = p["min_sync"] = None
    return result


def load(build, mode):
    options = {mode: True} if mode != "base" else {}
    cases = {}
    for name, args in matrix(**options):
        record = decode(read_log(build/mode/(name+".log")))
        record["options"] = args.split()
        cases[name] = record
    return cases


def study(build):
    installed = load(build, "windows")
    runs = {"installed": installed}
    for mode in ("base", "variants", "queues"):
        cases = load(build, mode)
        for name in (cases.keys() if mode == "base" else STD):
            control = installed[name]
            for key in ("config", "pi", "sd", "wait", "tail", "pins", "slice"):
                if control[key] != cases[name][key]:
                    raise ValueError(f"{mode}/{name}: changed {key} control")
        if mode != "base":
            runs[mode] = {k: v for k, v in cases.items() if k not in STD}
    paired = {}
    for name, row in installed.items():
        conf = row["config"]
        if conf["mode"] != 3:
            continue
        sd_name = "sd" + (name if name in ("same", "offset") else "")
        if conf["phase"]:
            sd_name = "sdphase" + str(conf["phase"])
        sd = installed[sd_name]
        pi_name = {65536: "pi64", 5120: "pi5", 4096: "pi_4096b", 512: "pi_512b"}[conf["length"]]
        if name.startswith("short_phase_"):
            pi_name = "pi_" + name
        elif conf["phase"]:
            pi_name = "piphase" + str(conf["phase"])
        elif row["debt"]["skew"]:
            pi_name = "pi" + name
        pi = installed[pi_name]
        if (sd["config"]["dest"] != conf["dest"] or sd["config"]["phase"] != conf["phase"]
                or pi["config"]["phase"] != conf["phase"] or pi["debt"]["skew"] != row["debt"]["skew"]
                or pi["config"]["length"] != conf["length"]):
            raise ValueError("unmatched controls: " + name)
        paired[name] = dict(pi_control=pi_name, sd_control=sd_name,
                            head_delta=row["sd"]["head"] - sd["sd"]["head"],
                            request_span_delta_ps=row["pi"]["span_ps"] - pi["pi"]["span_ps"],
                            interior_delta_bytes=row["slice"]["rx_bytes"]-row["slice"]["sd_bytes"])
    return dict(clock_hz=CLOCK, bin_ticks=65536, origin="TAIL write task return",
                paired=paired, **runs)


def metrics(data):
    cases = data["installed"]
    ref = cases["both64"]
    joint = [cases[k] for k in data["paired"]]
    failed = [c for c in data["variants"].values() if not c["valid"]]
    out = {"installed_pairs": len(joint), "invalid_variants": len(failed),
           "max_head_penalty": max(x["head_delta"] for x in data["paired"].values()),
           "min_pi_available": min(c["pi"]["min_available"] for c in joint),
           "max_uncommitted_bytes": max(c["debt"]["peak"] for c in joint),
           "max_clock_stop": max(c["sd"]["stop"] for c in joint),
           "max_drain": max(c["tail"][f"tail{i}"] for c in joint for i in (0,1)),
           "pi_invalid_words": sum(c["pi"]["bad"] for c in joint),
           "large_pi_bad": data["variants"]["large_both64"]["pi"]["bad"],
           "deep_blocked": data["queues"]["deep_both64"]["sd"]["blocked"],
           "joint_blocked": ref["sd"]["blocked"], "joint_head": ref["sd"]["head"]}
    out.update({key+"_MBps": val for key, val in ref["rates_MBps"].items()})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--task", default="trial-dlq.12.45.22.1")
    args = p.parse_args()
    data = study(args.build)
    values = metrics(data)
    print(json.dumps(values, indent=2))
    if args.out:
        here = Path(__file__).resolve().parent
        revision = subprocess.check_output(["git", "-C", str(here), "log", "-1", "--format=%H", "--", "."],
                                           text=True).strip()
        if not revision:
            raise ValueError("set the simulator revision before tracking")
        identity = dict(study="image-c-joint-saturated-pin", task=args.task, code=revision,
                        simulator="Verilator 5.054, mac.local", bench="mac.local:"+str(args.build),
                        rtl="Image C rtl-e fpga1222-e-m117-s33n",
                        control="Same-run isolated PI and SD cases identified per case in service.paired",
                        prior_mixed_rows="5fb15d1694b043a0b7b6d79d5bb278d7",
                        identity="Offline chip simulation. Two independent 256-sector CMD18 reads, 640 KiB disjoint PI, PWD0 and fixed 450 ns pauses. No model, ROM or device.")
        args.out.mkdir(parents=True, exist_ok=True)
        for key, obj in (("service", data), ("tracking-metrics", values),
                         ("tracking-identity", identity),
                         ("tracking-artifacts", {"service": "service.json", "metrics": "tracking-metrics.json"})):
            (args.out / (key+".json")).write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
