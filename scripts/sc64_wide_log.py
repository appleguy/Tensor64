"""Decode the wide-display experiment, preserving the Count and VI brackets."""
from collections import deque

import q8_pipe_log as pipe
import q8_sd_engine as engine
import sc64_joint_log as joint
from sc64_placement_log import PI_KEYS
from sc64_trace import MASK, fields, uint

PLAN = ("WIDE,PLAN,cases=72,frames=3,rotations=4,page=131072,pages=16,"
        "window=458752,guard=2048,target=194")
END = "WIDE,END,cases=72,errors=0"
FRAMES = (0x292a00, 0x2dda40, 0x700000)
WINDOWS = (0x60000, 0x210000, 0x340000, 0x62c000)
WIDTHS = ((27648, 4, 28672), (80640, 1, 81920), (52224, 2, 53248))
HALF = [(width, rot, frame) for width in WIDTHS
        for rot in range(len(WINDOWS)) for frame in range(len(FRAMES))]
ORDER = HALF + HALF[::-1]


def read(rows, tag, keys, name=None, *, family="WIDE"):
    row = engine._pop(rows).split(",")
    values = fields(row[2:])
    if (row[:2] != [family, tag] or values.pop("case", None) != name
            or set(values) != set(keys.split())):
        raise ValueError(f"{name}: invalid {family} {tag}")
    return {k: v if k in ("mode", "layout") else uint(v, 32) for k, v in values.items()}


def verify(lines):
    rows = deque(lines)
    image = read(rows, "IMAGE", "mode boot tuned fast_raw trace_raw ok")
    if ((image["mode"], image["boot"], image["tuned"], image["fast_raw"] >> 16,
         image["trace_raw"] >> 16, image["ok"]) !=
            ("image_c", 0x03071240, 0x000f0028, 0x5b00, 0x0800, 1)
            or engine._pop(rows) != PLAN):
        raise ValueError("unsupported image or wide plan")
    cases = []
    for number, ((chunk, per_page, stride), rot, frame) in enumerate(ORDER):
        name = f"w{number}"
        n = per_page * 16
        arm = read(rows, "ARM", "pass frame rot chunk fragments per_page stride cart", name)
        if arm != {"pass": number, "frame": frame, "rot": rot, "chunk": chunk,
                   "fragments": n, "per_page": per_page, "stride": stride, "cart": joint.PI_BASE}:
            raise ValueError(f"{name}: wrong geometry, rotation or origin")
        view = read(rows, "VI", "control origin width v_sync v_start x_scale y_scale target", name)
        if view != dict(control=0x3202, origin=FRAMES[frame], width=640, v_sync=525,
                        v_start=0x002501ff, x_scale=1024, y_scale=1024, target=194):
            raise ValueError(f"{name}: wrong wide VI settings")
        t = read(rows, "TIME", "pre_lo pre_line pre_hi post_lo post_line post_hi origin_end v_start_end", name)
        origin = t["pre_lo"]
        for key in ("pre_lo", "pre_hi", "post_lo", "post_hi"):
            t[key] = (t[key] - origin) & MASK
        if (not t["pre_hi"] <= t["post_lo"] <= t["post_hi"] < 1 << 31
                or t["pre_line"] != view["target"] or t["post_line"] > view["v_sync"]
                or t["origin_end"] != view["origin"] or t["v_start_end"] != view["v_start"]):
            raise ValueError(f"{name}: unstable display or invalid timing")
        raw = [read(rows, "PI", PI_KEYS, name) for _ in range(n)]
        anchor = dict(case=name, origin_count=origin, post_count=t["pre_hi"], first_poll=t["post_lo"])
        pi = list(joint.fragments(raw, anchor, chunk, 0))
        for i, p in enumerate(pi):
            # Each fixed 128 KiB source page is sampled in identical order.
            page, offset = divmod(i, per_page)
            p["cart"] = joint.PI_BASE + page * 131072 + offset * stride
            p["dram"] = WINDOWS[(i + rot) % 4] + (i // 4) * stride
            p["vi"] = raw[i]["vi"]
            p["vi_hi"] = (raw[i]["vi_hi"] - origin) & MASK
            limit = pi[i+1]["launch_lo"] if i+1 < n else t["post_lo"]
            if p["vi"] > view["v_sync"] or not p["join_hi"] <= p["vi_hi"] <= limit:
                raise ValueError(f"{name}: VI sample outside PI gap")
        check = read(rows, "CHECK", "pi_bytes pi_bad pi_guard frame_bad frame_guard ok", name)
        if check != dict(pi_bytes=chunk*n, pi_bad=0, pi_guard=0, frame_bad=0, frame_guard=0, ok=1):
            raise ValueError(f"{name}: data or guard mismatch")
        p = read(rows, "PROFILE", "pass boot data restored fast_on fast_end fast_off ok")
        profile = pipe.check_profile(dict(p, mode="image_c"), image, number)
        cases.append(dict(case=name, arm=arm, origin_count=origin, chunk=chunk, frame=frame,
                          rot=rot, view=view, stamps=t, pi=pi, check=check, profile=profile,
                          min_words=profile["fast_end"] & 31))
    if list(rows) != [END]:
        raise ValueError("unexpected wide records or missing terminal")
    return dict(mode="image_c", image=image, cases=cases, timing_usable=True,
                units="Count relative to pre_lo. VI_CURRENT in raw half-lines after PI ack.")
