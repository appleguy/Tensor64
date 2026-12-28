"""A fixed PI source with a permuted RDRAM destination and two scan phases."""
from collections import deque

import q8_pipe_log as pipe
import q8_sd_engine as engine
import sc64_joint_log as joint
from sc64_trace import MASK, fields, uint

END = "PLACE,END,cases=16,errors=0"
PLAN = "PLACE,PLAN,cases=16,pi_bytes=4194304,swap=0x00200000,guard=2048"
HALF = "16A0 16A2 16B2 16B0 64B0 64B2 64A2 64A0".split()
ORDER = HALF + HALF[::-1]
PI_KEYS = "id launch_lo len_lo launch_hi poll_lo status busy_lo idle_hi final join_hi vi vi_hi"


def read(rows, tag, keys, name=None):
    row = engine._pop(rows).split(",")
    values = fields(row[2:])
    if (row[:2] != ["PLACE", tag] or values.pop("case", None) != name
            or set(values) != set(keys.split())):
        raise ValueError(f"{name}: invalid PLACE {tag}")
    return {k: v if k in ("mode", "phase") else uint(v, 32) for k, v in values.items()}


def verify(lines, *, high_frame=False):
    rows = deque(lines)
    image = read(rows, "IMAGE", "mode boot tuned fast_raw trace_raw ok")
    if (image["mode"] != "image_c" or image["boot"] != 0x03071240
            or image["tuned"] != 0x000f0028 or image["fast_raw"] >> 16 != 0x5b00
            or image["trace_raw"] >> 16 != 0x0800 or image["ok"] != 1
            or engine._pop(rows) != PLAN):
        raise ValueError("unsupported profile or placement plan")
    cases = []
    config = None
    for number, label in enumerate(ORDER):
        name = f"{label}_{number}"
        chunk, phase, mask = int(label[:2]) << 10, label[2], int(label[3]) << 20
        n = joint.TOTAL // chunk
        arm = read(rows, "ARM", "pass phase mask chunk fragments cart dram", name)
        dram = arm["dram"]
        if (arm != {"pass":number, "phase":phase, "mask":mask, "chunk":chunk,
                    "fragments":n, "cart":joint.PI_BASE, "dram":dram}
                or dram % 2048 or not 2048 <= dram <= (8<<20)-joint.TOTAL-2048):
            raise ValueError("unexpected treatment or PI range")
        view = read(rows, "VI", "control origin width v_sync v_start x_scale y_scale target", name)
        current = (dram, {k:v for k,v in view.items() if k != "target"})
        if config is not None and current != config:
            raise ValueError("VI or PI base changed")
        config = current
        first, end = (view["v_start"] >> 16) & 1023, view["v_start"] & 1023
        target = first+48 if phase == "A" else end+58
        target += target & 1
        if high_frame:
            # Keep the new bank-four experiment distinct from the old guest.
            frame_ok = (dram == 0x58000 and view["origin"] == 0x480000
                        and dram + joint.TOTAL + 2*2048 <= view["origin"])
        else:
            frame_ok = 0 < view["origin"] <= dram-2048-320*256
        if ((view["control"] & 0x43) != 2 or view["width"] != 320
                or view["y_scale"] & 4095 != 1024 or end-first != 256
                or not frame_ok
                or not target == view["target"] < view["v_sync"] <= 1024):
            raise ValueError("VI display or guard configuration")
        t = read(rows, "TIME", "pre_lo pre_line pre_hi post_lo post_line post_hi origin_end v_start_end", name)
        origin = t["pre_lo"]
        for k in ("pre_lo", "pre_hi", "post_lo", "post_hi"):
            t[k] = (t[k] - origin) & MASK
        if (not t["pre_hi"] <= t["post_lo"] <= t["post_hi"] < 1<<31
                or t["pre_line"] != target or t["post_line"] > 1023
                or t["origin_end"] != view["origin"] or t["v_start_end"] != view["v_start"]):
            raise ValueError("changed VI or wrong phase")
        raw = [read(rows, "PI", PI_KEYS, name) for _ in range(n)]
        anchor = dict(case=name, origin_count=origin, post_count=t["pre_hi"], first_poll=t["post_lo"])
        pi = list(joint.fragments(raw, anchor, chunk, dram))
        for i,p in enumerate(pi):
            p["dram"] = dram + ((i*chunk) ^ mask)
            p["vi"] = raw[i]["vi"]
            p["vi_hi"] = (raw[i]["vi_hi"] - origin) & MASK
            limit = pi[i+1]["launch_lo"] if i+1<n else t["post_lo"]
            if p["vi"] > 1023 or not p["join_hi"] <= p["vi_hi"] <= limit:
                raise ValueError("scanline sample outside inter-request gap")
        check = read(rows, "CHECK", "pi_bytes pi_bad pi_guard ok", name)
        if check != dict(pi_bytes=joint.TOTAL, pi_bad=0, pi_guard=0, ok=1):
            raise ValueError("PI data or guard mismatch")
        p = read(rows, "PROFILE", "pass boot data restored fast_on fast_end fast_off ok")
        profile = pipe.check_profile(dict(p,mode="image_c"), image, number)
        cases.append(dict(case=name, arm=label, origin_count=origin, chunk=chunk, phase=phase,
                          dram=dram, mask=mask, view=view, stamps=t, pi=pi, check=check,
                          profile=profile, min_words=profile["fast_end"] & 31))
    if list(rows) != [END]:
        raise ValueError("unexpected placement records or missing terminal")
    return dict(mode="image_c", image=image, cases=cases, timing_usable=True,
                units="Count relative to pre_lo. VI_CURRENT in raw half-lines after PI ack.")
