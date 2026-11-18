"""Offline Falcon video timing joined to the complete, exact raw-SD cadence transcript."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess

from . import audit_falcon_w8_raw_tapes as raw

FRAME_GAP_LIMIT = Fraction(1, 20)  # require <= 50 ms between both bracketing frames
TARGET = Fraction(3, 4)
COUNTS = 33  # PREFILL count 0, and DECODE counts 1 .. 32


def to_ms(value):
    return float(value * 1000)


def brackets(video_probe, marks):
    streams = video_probe["streams"]
    if len(streams) != 1:
        raise ValueError("expected exactly one selected video stream")
    time_base = Fraction(streams[0]["time_base"])
    if time_base <= 0:
        raise ValueError("invalid video time base")
    if any("pts" not in f for f in video_probe["frames"]):
        raise ValueError("all frames need recorded presentation timestamps")
    stamps = [int(f["pts"]) * time_base for f in video_probe["frames"]]
    if any(a >= b for a, b in zip(stamps, stamps[1:])):
        raise ValueError("frame timestamps must strictly increase in presentation order")
    if len(marks) != COUNTS:
        raise ValueError("missing or duplicate display counts")
    edges = []
    for i, row in enumerate(marks):
        a, b = row["before"], row["first"]
        if (type(a) is not int or type(b) is not int or not 0 <= a < b < len(stamps)
                or b != a + 1 or (i and a < marks[i-1]["first"])):
            raise ValueError("frame annotations must be adjacent and ordered")
        phase_before = "BOOT" if i == 0 else "PREFILL" if i == 1 else "DECODE"
        count_before = None if i == 0 else i - 1
        if (row["before_phase"], row["before_count"], row["phase"], row["count"]) != (
                phase_before, count_before, "PREFILL" if i == 0 else "DECODE", i):
            raise ValueError("wrong before/after status transition")
        if stamps[b] - stamps[a] > FRAME_GAP_LIMIT:
            raise ValueError("display transition is not bracketed within 50 ms")
        edges.append((stamps[a], stamps[b]))
    first, last = marks[0]["before"], marks[-1]["first"]
    if any(stamps[i+1] - stamps[i] > FRAME_GAP_LIMIT for i in range(first, last)):
        raise ValueError("video gap inside the marked token span")
    return edges


def elapsed(a, b):
    return max(Fraction(0), b[0] - a[1]), b[1] - a[0]


def summary(edges, cadence):
    if len(edges) != COUNTS or len(cadence["steady_intervals_ticks"]) != 31:
        raise ValueError("expected 32 status publishes and 31 steady intervals")
    prefill = elapsed(edges[0], edges[1])
    steady = [elapsed(a, b) for a, b in zip(edges[1:], edges[2:])]
    # The mean uses the two span endpoints, not a sum of independent frame
    # uncertainties. The common interior endpoints cancel exactly.
    mean = tuple(x/31 for x in elapsed(edges[1], edges[-1]))
    worst = tuple(max(v[i] for v in steady) for i in (0, 1))
    return {
        "visible_prefill_to_first_status_ms_bounds": [to_ms(x) for x in prefill],
        "visible_steady_ms_per_token_bounds": [[to_ms(x) for x in pair] for pair in steady],
        "visible_steady_mean_ms_bounds": [to_ms(x) for x in mean],
        "visible_steady_max_ms_bounds": [to_ms(x) for x in worst],
        "visible_intervals_certainly_above_750_ms": sum(lo > TARGET for lo, hi in steady),
        "visible_intervals_possibly_above_750_ms": sum(hi > TARGET for lo, hi in steady),
        "guest_same_run_status_mean_ms_nominal": cadence["steady_mean_ms_nominal"],
        "physical_admission_or_origin_verified": False,
        "release_speed_gate_verified": False,
        "scope": ("External visible status timing conditional on reviewed, continuous unretimed video "
                  "from the exact admitted run; not decoded-text paint, boot, tokenizer, or user latency."),
    }


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(args):
    paths = {name: args[name] for name in raw.ARTIFACTS}
    pins = {name: args[name + "_sha256"] for name in raw.ARTIFACTS}
    if digest(args["video"]) != args["video_sha256"]:
        raise ValueError("video did not match its independent pin")
    annotation_bytes = args["annotations"].read_bytes()
    if hashlib.sha256(annotation_bytes).hexdigest() != args["annotations_sha256"]:
        raise ValueError("annotations did not match their independent pin")
    annot = json.loads(annotation_bytes)
    if (annot["video_sha256"], annot["sram_sha256"], annot["rom_sha256"]) != (
            args["video_sha256"], pins["sram"], pins["rom"]):
        raise ValueError("video and raw tape bundle identity mismatch")
    parity = raw.audit(paths, pins, runtime_prompt=True, profile=True, cadence=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                            "-show_entries", "stream=time_base:frame=pts",
                            "-of", "json", str(args["video"])], check=True, capture_output=True, timeout=240)
    probe_frames = json.loads(probe.stdout)
    if digest(args["video"]) != args["video_sha256"]:
        raise ValueError("video changed while decoding")
    return {
        "tape": parity,
        "video_sha256": args["video_sha256"],
        "annotations_sha256": args["annotations_sha256"],
        "visible_cadence": summary(brackets(probe_frames, annot["frames"]), parity["cadence"]),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (*raw.ARTIFACTS, "video", "annotations"):
        cli.add_argument("--"+name.replace("_", "-"), type=Path, required=True)
        cli.add_argument("--"+name.replace("_", "-")+"-sha256", required=True)
    print(json.dumps(run(vars(cli.parse_args())), indent=2, sort_keys=True))
