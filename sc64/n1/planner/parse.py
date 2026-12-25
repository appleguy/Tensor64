#!/usr/bin/env python3
"""parse.py LOG OUT: measure.c's console log to CSV tables, the simplest planner models fitted on the `fit` rows only, and
their error on the `held` rows. Times in the CSVs are microseconds, rates MB/s (1e6 bytes/s). Model forms were fixed before the run."""
import csv, json, os, statistics, sys

TICK_US = 1 / 46.875
USERS = ("cpu", "rsp", "rdp", "pi")


def rows(path):
    for line in open(path, errors="replace"):
        i = line.find("PM,")
        if i >= 0:
            yield line[i:].strip().split(",")[1:]


def write(out, name, head, body):
    with open(os.path.join(out, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(body)


def line_fit(pts):
    """least squares of relative error: t = fixed + n * per_byte"""
    s = [[0.0] * 3 for _ in range(2)]
    for n, t in pts:
        a = (1 / t, n / t)
        for i in range(2):
            for j in range(2):
                s[i][j] += a[i] * a[j]
            s[i][2] += a[i]
    det = s[0][0] * s[1][1] - s[0][1] * s[1][0]
    return (s[0][2] * s[1][1] - s[0][1] * s[1][2]) / det, (s[0][0] * s[1][2] - s[1][0] * s[0][2]) / det


def err(pairs):
    e = [abs(p / m - 1) for p, m in pairs]
    return {"cells": len(e), "median_pct": round(100 * statistics.median(e), 1), "worst_pct": round(100 * max(e), 1)} if e else {}


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


RI_HEAD = ("set work phase mask rep units start_count end_count start_line end_line "
           "start_pi end_pi start_sp end_sp start_dp_bytes end_dp_bytes sp_dmas check flags").split()
RI_LOADS = {0: "solo", 1: "pi", 2: "sp", 4: "rdp", 3: "pi+sp", 6: "sp+rdp"}


def parse_ri(log, out, raw):
    """Validate RI v1 before fitting. Retain all attempts, including window rejects."""
    config_head = "version ctrl origin width v_sync h_video v_video x_scale y_scale rdp_list_bytes".split()
    config, end, samples = [], [], []
    for tag, *r in raw:
        if tag == "ri_sample" and len(r) == len(RI_HEAD):
            samples.append((*r[:3], *(int(x) for x in r[3:])))
        elif tag == "ri_config" and len(r) == len(config_head):
            config.append(dict(zip(config_head, map(int, r))))
        elif tag == "ri_end" and len(r) == 2:
            end.append(tuple(map(int, r)))
        else:
            raise ValueError(f"invalid {tag} record")
    write(out, "ri_samples.csv", RI_HEAD, samples)
    if len(config) != 1 or config[0]["version"] != 1 or end != [(len(samples), 0)]:
        raise ValueError("missing RI v1 config, incomplete sweep, or fatal ROM error")
    vi = config[0]
    top, bottom = (vi["v_video"] >> 16) & 1023, vi["v_video"] & 1023
    if (vi["ctrl"] & 0x43 != 2 or not vi["origin"] or vi["width"] != 320 or not vi["h_video"]
            or top <= 22 or bottom <= top + 22 or bottom >= vi["v_sync"] or vi["rdp_list_bytes"] <= 40):
        raise ValueError("RI v1 requires a 320-wide progressive 16-bit VI setup with usable windows")
    phases = {"active": (top + 8, bottom - 8), "blank": (8, top - 8)}
    work_units = {"geometry": 512, "stores": 192}
    valid, seen = {}, set()
    for row in samples:
        r = dict(zip(RI_HEAD, row))
        work, phase, mask, rep = (r[k] for k in ("work", "phase", "mask", "rep"))
        cell = work, phase, mask
        key = (*cell, rep)
        split = "held" if mask in (3, 6) else "fit"
        if (key in seen or work not in work_units or phase not in phases or mask not in RI_LOADS
                or not 0 <= rep < 5 or r["set"] != split or r["units"] != work_units[work]):
            raise ValueError(f"unexpected RI sample identity {key}")
        seen.add(key)
        if r["flags"] & ~7:
            raise ValueError(f"fatal RI sample {key}, flags={r['flags']}")
        if r["flags"]:
            continue
        lo, hi = phases[phase]
        ticks = (r["end_count"] - r["start_count"]) & 0xffffffff
        if (not (0 < ticks <= 46875 and lo <= r["start_line"] <= r["end_line"] < hi)
                or r["check"] != (17080908 if work == "geometry" else 0)):
            raise ValueError(f"bad RI timing, phase or result witness for {key}")
        if mask & 1 and any(r[k] & 5 != 1 for k in ("start_pi", "end_pi")):
            raise ValueError(f"missing PI overlap for {key}")
        if mask & 2 and ((r["start_sp"] | r["end_sp"]) & 1 or r["sp_dmas"] < 2):
            raise ValueError(f"missing SP overlap for {key}")
        if mask & 4 and not 40 < r["start_dp_bytes"] <= r["end_dp_bytes"] < vi["rdp_list_bytes"]:
            raise ValueError(f"missing RDP overlap for {key}")
        valid.setdefault(cell, []).append(ticks / r["units"])

    cells, errors = [], []
    for work in work_units:
        for phase in phases:
            med = {}
            for mask in RI_LOADS:
                values = valid.get((work, phase, mask), ())
                if any((work, phase, mask, rep) not in seen for rep in range(5)) or len(values) < 3:
                    raise ValueError(f"need five attempts and at least three valid samples for {(work, phase, mask)}")
                med[mask] = statistics.median(values)
            solo = med[0]
            for mask, load in RI_LOADS.items():
                held = mask in (3, 6)
                predicted = med[mask & -mask] * med[mask & (mask - 1)] / solo if held else ""
                if held:
                    errors.append((predicted, med[mask]))
                cells.append(("held" if held else "fit", work, phase, load, len(valid[work, phase, mask]),
                              med[mask], med[mask] / solo, predicted))
    write(out, "ri_cells.csv", ("set work phase load valid median_count_per_unit slowdown_vs_solo "
                                "predicted_count_per_unit").split(), cells)
    summary = {"log": log, "ri": {"vi": vi, "attempts": len(samples), "valid": sum(map(len, valid.values())),
                                  "held_multiplied_error": err(errors)}}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


def parse_fpu(log, out, raw):
    """Pair the 32- and 64-operation warm bodies so fixed loop costs cancel."""
    names = {"integer", "mul.s.pow2", "mul.d.pow2"}
    names.update(f"{op}.{fmt}.{path}" for op in ("add", "mul", "div") for fmt in ("s", "d")
                 for path in ("ind", "dep", "ind_int", "dep_int", "waw"))
    config, end, samples = [], [], []
    for tag, *r in raw:
        if tag == "fpu_config" and len(r) == 7:
            config.append((*map(int, r[:4]), *r[4:]))
        elif tag == "fpu_end" and len(r) == 2:
            end.append(tuple(map(int, r)))
        elif tag == "fpu_sample" and len(r) == 8:
            work, rep, width, start, done, result, retired, bad = r
            samples.append((work, int(rep), int(width), int(start), int(done),
                            result, int(retired), int(bad)))
        else:
            raise ValueError(f"invalid {tag} record")
    write(out, "fpu_samples.csv", "work rep width start_count end_count result integer check_failed".split(),
          samples)
    if (len(config) != 1 or config[0][:4] != (1, len(names), 5, 128)
            or end != [(len(samples), 0)]):
        raise ValueError("incomplete FPU v1 sweep or failing guest check")
    _, _, repeats, loops, prid, fcr0, fcsr = config[0]
    ticks = {}
    for name, rep, width, start, done, result, retired, bad in samples:
        key = name, rep, width
        count = (done - start) & 0xffffffff
        expected = width * loops if name == "integer" or name.endswith("_int") else 0
        if key in ticks or bad or not count or retired != expected or len(result) != 16:
            raise ValueError(f"invalid FPU sample {key}")
        ticks[key] = count
    if ticks.keys() != {(name, rep, width) for name in names for rep in range(repeats)
                        for width in (32, 64)}:
        raise ValueError("missing or unexpected FPU samples")
    cells = {}
    for name in sorted(names):
        cycles = [2 * (ticks[name, rep, 64] - ticks[name, rep, 32]) / (32 * loops)
                  for rep in range(repeats)]
        if min(cycles) <= 0:
            raise ValueError(f"nonpositive FPU timing for {name}")
        cells[name] = {"median_cycles": statistics.median(cycles), "min_cycles": min(cycles),
                       "max_cycles": max(cycles)}
    summary = {"log": log, "prid": prid, "fcr0": fcr0, "fcsr": fcsr, "samples": len(samples),
               "cells": cells}
    write(out, "fpu_cells.csv", ("work", "median_cycles", "min_cycles", "max_cycles"),
          ((name, *cell.values()) for name, cell in cells.items()))
    with open(os.path.join(out, "fpu_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def main(log, out):
    os.makedirs(out, exist_ok=True)
    pi, sd, sdq, bus, meta = [], {}, {}, {}, []
    ri, fpu = [], []
    for r in rows(log):
        if r[0] == "pi":
            pi.append((r[1], r[2], int(r[3]), *(int(x) * TICK_US for x in r[4:7])))
        elif r[0] in ("sd", "sdq"):
            d = sd if r[0] == "sd" else sdq
            d.setdefault((r[1], r[2], int(r[3]), r[4]), []).extend(int(x) * TICK_US for x in r[5:])
        elif r[0] == "bus":
            vi, cpu, gap, rsp, delay, wr, rdp, pib, ticks, cb, rb, rt, db, pb, rep = [int(x) for x in r[2:17]]   # later fields: errors, video registers (hex)
            key = (r[1], vi, cpu, gap, rsp, delay, wr, rdp, pib)
            sec = ticks * TICK_US
            bus.setdefault(key, []).append((cb / sec if cpu else 0, rb / (rt * TICK_US) if rsp else 0, db / sec if rdp else 0, pb / sec if pib else 0))
        elif r[0].startswith("ri_"):
            ri.append(r)
        elif r[0].startswith("fpu_"):
            fpu.append(r)
        else:
            meta.append(",".join(r))
    if fpu:
        return parse_fpu(log, out, fpu)
    if ri:
        return parse_ri(log, out, ri)
    summary = {"log": log, "meta": meta}

    write(out, "pi.csv", "set profile bytes min_us median_us max_us".split(), [(s, p, n, *(f"{x:.3f}" for x in t)) for s, p, n, *t in pi])
    summary["pi"] = {}
    for prof in ("fast", "slow", "boot"):
        fit = [(n, t[1]) for s, p, n, *t in pi if p == prof and s == "fit"]
        if len(fit) < 2:
            continue
        fixed, per = line_fit(fit)
        held = [(fixed + per * n, t[1]) for s, p, n, *t in pi if p == prof and s == "held"]
        summary["pi"][prof] = {"fixed_us": round(fixed, 3), "MB_per_s": round(1 / per, 2), "fit": err([(fixed + per * n, t) for n, t in fit]), "held": err(held)}

    lat = []
    for name, d in (("one_job", sd), ("batch", sdq)):
        for (s, path, k, load), v in d.items():
            lat.append((name, s, path, k, load, len(v), *(round(pct(v, q)) for q in (0, .1, .5, .9, .99)), round(max(v)), round(statistics.mean(v))))
    write(out, "sd.csv", "kind set path sectors_or_depth load n min_us p10_us p50_us p90_us p99_us max_us mean_us".split(), lat)
    summary["sd"] = {}
    for kind, path, load_fit, load_held in (("one_job", "firmware", "none", "none"), ("one_job", "queued", "none", "none"), ("one_job", "queued", "none", "pi"), ("batch", "queued", "none", "none")):
        d = sd if kind == "one_job" else sdq
        fit = {k: v for (s, p, k, l), v in d.items() if p == path and l == load_fit and s == "fit"}
        held = {k: v for (s, p, k, l), v in d.items() if p == path and l == load_held and s == "held"}
        if len(fit) < 2 or not held:
            continue
        label = f"{kind}_{path}" + ("_beside_pi_from_unloaded" if load_held == "pi" else "")
        summary["sd"][label] = {}
        for q in (.5, .9, .99):
            fixed, per = line_fit([(k, pct(v, q)) for k, v in fit.items()])
            summary["sd"][label][f"p{int(q * 100)}"] = {"fixed_us": round(fixed, 1), "per_unit_us": round(per, 2), "held": err([(fixed + per * k, pct(v, q)) for k, v in held.items()])}

    med = {k: tuple(statistics.median(x[i] for x in v) for i in range(4)) for k, v in bus.items()}
    write(out, "bus.csv", "set vi cpu cpu_gap rsp_bytes rsp_delay rsp_write rdp pi_bytes reps cpu_MBps rsp_MBps rdp_MBps pi_MBps".split(),
          [(*k, len(bus[k]), *(f"{x:.2f}" for x in v)) for k, v in sorted(med.items())])

    # a user's variant: (user index, its own settings)
    def users(key):
        _, _, cpu, gap, rsp, delay, wr, rdp, pib = key
        return {u: var for u, var, on in ((0, (cpu, gap), cpu), (1, (rsp, delay, wr), rsp), (2, (rdp,), rdp), (3, (pib,), pib)) if on}

    FULL = {0: (1, 0), 1: (2048, 0, 0), 2: (1,), 3: (65536,)}
    summary["bus"] = {}
    held = []
    for vi in (1, 0):
        fit = {k: v for k, v in med.items() if k[0] == "fit" and k[1] == vi}
        alone = {(u, var): v[u] for k, v in fit.items() if len(users(k)) == 1 for u, var in users(k).items()}
        factor = {}                      # (victim, other) -> alone rate / rate beside the other, both at full settings
        for k, v in fit.items():
            us = users(k)
            if len(us) == 2 and all(us[u] == FULL[u] for u in us):
                a, b = us
                factor[a, b] = alone[a, FULL[a]] / v[a]
                factor[b, a] = alone[b, FULL[b]] / v[b]
        preds = {"no_contention": [], "added_delay": [], "multiplied": []}
        for k, v in med.items():
            if k[0] != "held" or k[1] != vi:
                continue
            us = users(k)
            for u, var in us.items():
                base = alone.get((u, var), alone.get((u, FULL[u])))
                add, mul = 0.0, 1.0
                for o, ov in us.items():
                    if o == u or (u, o) not in factor:
                        continue
                    demand = min(1.0, alone.get((o, ov), alone[o, FULL[o]]) / alone[o, FULL[o]])
                    add += (factor[u, o] - 1) * demand
                    mul *= 1 + (factor[u, o] - 1) * demand
                preds["no_contention"].append((base, v[u]))
                preds["added_delay"].append((base / (1 + add), v[u]))
                preds["multiplied"].append((base / mul, v[u]))
                held.append((*k[1:], USERS[u], f"{v[u]:.2f}", f"{base:.2f}", f"{base / (1 + add):.2f}", f"{base / mul:.2f}"))
        summary["bus"][f"vi_{'on' if vi else 'off'}"] = {
            "alone_MBps": {USERS[u]: round(alone[u, FULL[u]], 1) for u in FULL if (u, FULL[u]) in alone},
            "slowdown_factor": {f"{USERS[a]}_beside_{USERS[b]}": round(x, 3) for (a, b), x in sorted(factor.items())},
            "held_error": {m: err(p) for m, p in preds.items()},
        }
    write(out, "bus_held.csv", "vi cpu cpu_gap rsp_bytes rsp_delay rsp_write rdp pi_bytes user measured_MBps no_contention added_delay multiplied".split(), held)
    # added after run-5 was seen: the fixed forms took a held setting's solo speed from the full setting, which is a gap in the
    # solo model, not in the contention model. Here the solo speed of an unmeasured setting comes from a time per transfer fitted
    # on fit rows: RSP a + bytes*b + loops*c, CPU line time linear in the nops, PI the line from the block-size table.
    summary["bus_fitted_solo"] = {}
    for vi in (1, 0):
        fit = {k: v for k, v in med.items() if k[0] == "fit" and k[1] == vi}
        alone = {(u, var): v[u] for k, v in fit.items() if len(users(k)) == 1 for u, var in users(k).items()}
        a, b = line_fit([(var[0], var[0] / v) for (u, var), v in alone.items() if u == 1 and var[1:] == (0, 0)])
        c = (2048 / alone[1, (2048, 512, 0)] - a - 2048 * b) / 512
        g = (16 / alone[0, (1, 64)] - 16 / alone[0, (1, 0)]) / 64
        def solo(u, var):
            if (u, var) in alone:
                return alone[u, var]
            if u == 1:
                return var[0] / (a + var[0] * b + var[1] * c)
            if u == 0 and var[0] == 1:
                return 16 / (16 / alone[0, (1, 0)] + var[1] * g)
            if u == 3 and "fast" in summary["pi"]:
                return var[0] / (summary["pi"]["fast"]["fixed_us"] + var[0] / summary["pi"]["fast"]["MB_per_s"])
            return alone[u, FULL[u]]
        factor = {}
        for k, v in fit.items():
            us = users(k)
            if len(us) == 2 and all(us[u] == FULL[u] for u in us):
                x, y = us
                factor[x, y] = alone[x, FULL[x]] / v[x]
                factor[y, x] = alone[y, FULL[y]] / v[y]
        preds = {"solo_only": [], "added_delay": [], "multiplied": [], "multiplied_cpu_stall_only": []}
        for k, v in med.items():
            if k[0] != "held" or k[1] != vi:
                continue
            us = users(k)
            for u, var in us.items():
                base = solo(u, var)
                add, mul = 0.0, 1.0
                for o, ov in us.items():
                    if o == u or (u, o) not in factor:
                        continue
                    demand = min(1.0, solo(o, ov) / alone[o, FULL[o]])
                    add += (factor[u, o] - 1) * demand
                    mul *= 1 + (factor[u, o] - 1) * demand
                preds["solo_only"].append((u, base, v[u]))
                preds["added_delay"].append((u, base / (1 + add), v[u]))
                preds["multiplied"].append((u, base / mul, v[u]))
                # the CPU slows only while it waits for memory, not while it computes
                best = 16 / (16 / base + 16 / alone[0, (1, 0)] * (mul - 1)) if u == 0 and var[0] == 1 else base / mul
                preds["multiplied_cpu_stall_only"].append((u, best, v[u]))
        summary["bus_fitted_solo"][f"vi_{'on' if vi else 'off'}"] = {
            "rsp_dma_fixed_us": round(a, 4), "rsp_dma_MB_per_s": round(1 / b, 1), "rsp_loop_us": round(c, 5),
            "held_error": {m: {"all": err([(x, y) for _, x, y in p]), **{USERS[i]: err([(x, y) for u, x, y in p if u == i]) for i in range(4)}} for m, p in preds.items()},
        }
    json.dump(summary, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
