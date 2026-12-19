"""Check raw g1score-compatible evidence plus N1-specific boot and identity sidecar.

No simulated output, self-reported speed or optional CRC can qualify an N1 release.
"""

import hashlib
import itertools
import json
import re
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np


def need(cond, message):
    if not cond:
        raise ValueError(message)


def digest(f):
    with Path(f).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hexid(value):
    return (
        isinstance(value, str)
        and re.fullmatch("[0-9a-f]{64}", value)
        and len(set(value)) > 1
    )


def index(rows):
    by_id = {r["prompt_id"]: r for r in rows}
    need(
        len(by_id) == len(rows) == 5
        and all(isinstance(i, str) and i.strip() for i in by_id),
        "five distinct trials",
    )
    return by_id


def host_ns(stamp):
    m = re.fullmatch(
        r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)", stamp
    )
    need(
        m and (m[3] == "Z" or (int(m[3][1:3]) < 24 and int(m[3][4:]) < 60)),
        "timestamp with offset",
    )
    base = datetime.fromisoformat(m[1] + m[3].replace("Z", "+00:00"))
    return int(base.timestamp()) * 10**9 + int((m[2] or "").ljust(9, "0"))


def check(root, *, replay_logits=False):
    """Optionally require raw CPU logits to rule out copied, mutually consistent CRCs."""
    root = Path(root)
    meta = json.loads((root / "boots.json").read_text())
    need(
        meta["source"] == "physical-n64"
        and meta["kernels"] == "real"
        and meta["sd"] == "real"
        and meta["display"] == [320, 240, 16],
        "real display, kernels and SD required",
    )
    for field in (
        "rom_sha256",
        "packed_export_sha256",
        "checkpoint_sha256",
        "tokenizer_sha256",
    ):
        need(hexid(meta[field]), field)
    need(isinstance(meta["run_id"], str) and meta["run_id"].strip(), "run ID")
    inputs = []
    for name, schema in [
        ("manifest", "t64.hil-manifest.v0"),
        ("capture", "t64.g1score.capture.v1"),
        ("replay", "t64.cpu-replay.v1"),
    ]:
        file = root / (name + ".json")
        need(digest(file) == meta[name + "_sha256"], "stale " + name)
        data = json.loads(file.read_text())
        need(
            data["schema"] == schema
            and data["run_id"] == meta["run_id"]
            and data["run_id"],
            "schema or run",
        )
        if name == "capture":
            high = data["rdram_high_water_bytes"]
            need(type(high) is int and 0 < high <= 8388608, "RDRAM")
        inputs.append(index(data["prompts"]))
    manifest, capture, replay = inputs
    boots = index(meta["boots"])
    need(
        boots.keys() == manifest.keys() == capture.keys() == replay.keys(), "prompt set"
    )
    need(
        len(
            {
                b["boot_id"].strip()
                for b in boots.values()
                if isinstance(b["boot_id"], str) and b["boot_id"].strip()
            }
        )
        == 5,
        "boot reuse",
    )
    prompts = set()
    if replay_logits:
        need(
            meta["replay_source"] == "packed-cpu"
            and hexid(meta["replay_engine_sha256"]),
            "replay engine",
        )
        need(meta["logit_format"] == "crc32-f32be-2048", "replay encoding")
    timings = {}
    workload = {}
    intervals = []
    spans = {}
    for pid, boot in boots.items():
        a, b, c = manifest[pid], capture[pid], replay[pid]
        need(
            boot["cold_boot"] is True
            and boot["guards_ok"] is True
            and boot["rollover_ok"] is True,
            pid + " boot, guards or rollover",
        )
        for counter in ("bad_words", "sd_failures", "dma_errors"):
            need(type(boot[counter]) is int and boot[counter] == 0, pid + " " + counter)
        need(
            a["packed_export_sha256"]
            == c["packed_export_sha256"]
            == meta["packed_export_sha256"],
            pid + " export",
        )
        sampler = a["sampler_settings"]
        need(
            isinstance(sampler, dict)
            and sampler
            and json.dumps(sampler, sort_keys=True, allow_nan=False)
            == json.dumps(c["sampler_settings"], sort_keys=True, allow_nan=False),
            pid + " sampler",
        )
        stamps, toks = a["token_timestamps"], b["tokens"]
        ids, crcs = c["token_ids"], c["token_logit_crcs"]
        n = len(ids)
        need(n == len(stamps) == len(toks) == len(crcs) and n >= 256, pid + " length")
        if replay_logits:
            # Only this sampler has a host-side replay check. Unknown sampler
            # spellings must not silently bypass the token choice test.
            need(sampler.get("mode") == "greedy", pid + " greedy replay required")
            prompt = boot["input_ids"]
            need(
                isinstance(prompt, list)
                and 0 < len(prompt) <= 128
                and all(type(v) is int and 0 <= v < 2048 for v in prompt),
                pid + " input IDs",
            )
            need(tuple(prompt) not in prompts, "same prompt under different IDs")
            prompts.add(tuple(prompt))
            workload[pid] = {"input_ids": prompt, "sampler": sampler, "committed": n}
            ref = root / ("replay-" + str(len(prompts) - 1) + ".f32be")
            need(
                ref.stat().st_size == n * 8192 and digest(ref) == boot["logits_sha256"],
                pid + " replay logits",
            )
            raw = np.memmap(ref, dtype=">f4", mode="r", shape=(n, 2048))
            need(np.isfinite(raw).all(), pid + " invalid logits")
        times = []
        for i, (t, token, x, crc) in enumerate(zip(stamps, toks, ids, crcs)):
            need(
                type(t["token_index"]) is int
                and type(token["token_index"]) is int
                and t["token_index"] == token["token_index"] == i,
                pid + " index",
            )
            need(
                token["committed"] is True and token["visible"] is True,
                pid + " hidden token",
            )
            need(
                type(x) is int
                and type(token["token_id"]) is int
                and 0 <= x < 2048
                and token["token_id"] == x,
                f"{pid} token {i}",
            )
            need(
                re.fullmatch("[0-9a-fA-F]{8}", crc)
                and token["logit_crc"].lower() == crc.lower(),
                f"{pid} CRC {i}",
            )
            if replay_logits:
                need(
                    zlib.crc32(raw[i].tobytes()) == int(crc, 16),
                    f"{pid} raw logit CRC {i}",
                )
                need(int(np.argmax(raw[i])) == x, f"{pid} argmax {i}")
            times.append(host_ns(t["host_time"]))
        need(all(a < b for a, b in itertools.pairwise(times)), pid + " nonmonotone")
        intervals.append((times[0], times[-1]))
        spans[pid] = {
            "boot_id": boot["boot_id"].strip(),
            "elapsed_ns": times[-1] - times[0],
            "start_ns": times[0],
        }
        timings[pid] = (times[-1] - times[0]) / (10**6 * (n - 1))
    intervals.sort()
    need(
        all(end < start for (_, end), (start, _) in itertools.pairwise(intervals)),
        "overlapping boots",
    )
    return {
        "ms_per_token": timings,
        "timed_spans": spans,
        "worst_ms": max(timings.values()),
        "high_water": high,
        "workload": workload,
        "boot_ids": [b["boot_id"].strip() for b in boots.values()],
        "reference_speed": max(timings.values()) <= 1000,
        "within_ceiling": max(timings.values()) <= 1200,
        "g1_stretch_memory": high <= 8357228,
        "g1_strict_memory": high <= 7597480,
        "raw_replay": replay_logits,
        "rom": meta["rom_sha256"],
        "export": meta["packed_export_sha256"],
        "checkpoint": meta["checkpoint_sha256"],
        "tokenizer": meta["tokenizer_sha256"],
        "run_id": meta["run_id"],
    }
