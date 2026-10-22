#!/usr/bin/env python3
"""ANALYTIC phase model v3 of the X5 v6 ROM schedules (P5 interrupt chain, 3 slots, G groups x 2 layers x R loops).

RECEIPT (v3 = v2 generalized; `x5v5_phase_model_v2.py` and its test are untouched; for (G, R) = (3, 2) with `steady_gap_ms=0`
this module reproduces v2's predictions exactly, enforced by the test):
  Generalized (v2 rule -> v3 rule):
  * LAYERS = 6, PASSES = 12, ORDER over 3 groups x 2 loops -> LAYERS = 2G, PASSES = 2GR,
    ORDER = [(g, r, l) for g in range(G) for r in range(R) for l in range(2)] (per-Sim attributes; calibration keeps v2's 3x2 order).
  * load k = step*6 + group*2 + layer -> k = pos*2G + 2g + l, slot k % 3 (unchanged), LOADS = 128 x 2G.
  * "slot freed at the last pass" (v2: loop index 1) -> loop r == R-1 (`pass_start`: is_last_pass = r + 1 == R).
  * v2's L2 / L3 / L4 / L5 rules were 3-group specific. The firmware semantics are slot gating plus the aux-poll stall, which the
    simulation implements directly, so no rule is hand-coded: load 2G*t+2 (slot 2) waits for load 2G*(t-1)+2G-1's last pass and is
    issued by `stream_token_end` -> `chain_token_end()` (TOKEN_BEG, one DMA later); load 2g+l of a step for g >= 1 is gated by the
    last pass of load k-3 (a layer of the previous group or an earlier slot occupant); records `c_l2_ms` (load 2Gt+2),
    `pe2_ms` (pass 2 end, only meaningful as "first group's last pass" for R = 2) and `c_last_ms` (load 2Gt+2G-1; `c_l5_ms` is an
    alias kept so (3,2) output equals v2's).
  * per-pass CPU constants: v2 indexed `cpu_pass[p]` over 12 passes; v3 uses `cpu_pass_class(r, l)` = median over the 3 calibrated
    groups of the passes with that (r, l), loop r >= 1 using the r = 1 value; the same for `asoft_pass`. For (G, R) = (3, 2) the
    per-index v2 values are kept (exact reproduction). Loop-0 passes (first use after a DMA) are ~40.1 ms, loop-1 ~38.2 ms at F1344.
  * ring fence: first pass of a layer (r = 0) waits for its load, passes r >= 1 pay `prep_r1` (v2 semantics, r = 2 included).
  * trace-overhead factor kappa (prefill is untraced) = 1 - overhead / (calibrated 12-pass CPU sum), a fraction, so builds with
    more passes scale it with their own CPU time.
  * v5 results (docs/research_notes/2026-10-20_x5v5_physical_results_v1.md) added one term v2 lacked: the untimed between-token
    harness gap (2.5 ms) of the steady loop, `steady_gap_ms` (default 0 in `Sim`, 2.52 ms in `--predict`; PI keeps streaming
    during it). It separates the timed `steady_ms` (TOKEN_BEG -> TOKEN_END) from the wall period (TOKEN_BEG -> next TOKEN_BEG).
    The value is the v5 F1344 median gap (2.51-2.53 ms, v5 captures; not an x5 v4 calibration input).
  HYPOTHESIS labels (no physical data for them; emitted under `hypotheses` per build in the output):
  * H-R2: loop r = 2 passes (R = 3 builds) use the r = 1 CPU constant (the calibration only has r = 0 and r = 1). Swept as
    `hyp_loop2_uses_r0_cpu`, which widens the interval.
  * H-G34: groups 3-4 (G = 4, 5 builds) use the median of the three calibrated groups' CPU constants (groups differ by <= 0.25 ms
    per pass in the calibration, but groups 3-4 were never measured). Covered by the cpu_scale sweeps (+-1%).
  * H-PREP: `prep_r1` (pass-to-pass bookkeeping) applies unchanged for r = 2 and for groups 3-4.
  * H-DMA: DMA time per layer (93.40 ms at F1344) and ISR/issue constants are independent of G and R (same layer size).
  * H-GAP: the 2.52 ms between-token gap is unchanged for G, R != (3, 2) (it is harness work independent of G, R).
  * H-SD: SD job / Engram stand-in times are unchanged for G, R != (3, 2); the hold policy blocks the issue of load 2Gt+2 as in v5.

EVIDENCE CLASS: ANALYTIC. A hand-written event-driven schedule model calibrated in-sample on the X5 v4 physical captures
(MEASURED-PHYS inputs, 3 sessions x 2 ROMs, `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures/*/trace/*.csv` and
`telemetry.txt`). It is not the SIM and not a measurement. No X5 v6 measurement exists or is used; v6 predictions are
frozen before any v6 console run. `--validate` is IN-SAMPLE: the 7 validated v4 cases are the data the constants were read from,
so residuals there are not out-of-sample skill. (X5 v5 scored 31/31 interval hits, largest residual -0.4%, for the (3, 2) shape.)

What changed from `x5v4_phase_model_v1.py` (v1 left untouched): v1 fitted a 24.9 ms "untimed inter-step gap" and gave load L2 a
head start. v2 has no free gap parameter. Every constant is a quantity read from the v4 traces (median over the 3 sessions, see
`calibrate()` and the frozen `CALIB`), and the schedule follows the firmware:
  * load k = step*6 + group*2 + layer -> slot k%3; it may issue when no DMA is pending, the chain is not stopped/held, and load
    k-3 has finished its last pass (retired at the next layer-pass start or in `stream_token_end`)
    [x5v4_ring_sched.h:ring_slot_free/ring_may_issue/ring_pass_start/ring_token_end; x5v4_chain.h:w7_chain_may_issue].
  * L2 (load 6t+2, slot 2) waits for load 6t-1 (L5 of the previous step, last pass 11), so it is released and issued by
    `stream_token_end` -> `chain_token_end()` after pass 11 of step t-1, before the head [x5v4_main.c:660-666]. In the v4
    last-token window it therefore issues at TOKEN_BEG (minus a measured per-policy lead) and completes one DMA later.
  * L3 (6t+3, slot 0) is gated on L0's last pass (pass 2), L4 (slot 1) on L1's last pass (pass 3), L5 (slot 2) on L2's last
    pass (pass 6); L3-L5 then run back to back (ISR re-issue on completion) [x5v4_chain.h:w7_chain_isr].
  * the inter-step code of the prefill loop (`sample_heap(); sc64aux_poll();` x5v4_main.c:818) ends in `sc64aux_poll()`, whose
    `io_read(SC64_SCR)` (sc64aux.c:333) is a PI-bus access that blocks until the in-flight PI DMA completes (libdragon `io_read`
    = `dma_wait_and_disable_interrupts()` + read, /Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/
    preview-39d0d6096130/src/dma.c:516-535; the libdragon the ROM was built with was not checked against that copy). Evidence
    (MEASURED-PHYS, X5P progress lines in each capture's guest_usb.log): prefill steps take 481.4 -> 488.7 ms (F1024 p5) and
    583.7 -> 591.0 ms (F1344 p5), longer than the CPU path (~433 / ~518 ms to the hook) and growing with context exactly as the
    PASS 0-2 softmax does (0.091 ms/step measured vs 3 x 4.05/128 = 0.095 ms/step), and in all 18 window traces load L2 issues
    within 0.4 ms of TOKEN_BEG. In the model the boundary stall makes TOKEN_BEG land on the completion of the load that was in
    flight at the hook (L1 of the next step), the ISR issuing L2 on the way; no free gap parameter is needed.
  * prefill steps run no head; the last v4 step is the only decoded token, so no next-token loads exist after it
    [x5v4_main.c:790-845]. `(i+1) % 16 == 0` prefill steps quiesce the chain (stop, drain, output, resume) [x5v4_main.c:811-816];
    the untimed output is 0 ms of chain time (parameter `quiesce_out_ms`, swept).
  * SD policies [x5v4_main.c:489-545, 603, 660-666]: tokstart quiesces at step start (waits for the in-flight DMA), runs the
    8-read job, resumes; deferred arms `sd_pending` + `sd_hold` at step start and runs the job at the first service point
    where no DMA is in flight (pass-0 fence-wait loop, `sd_service(false)`), forced at the layer-pass-1 deadline
    (`sd_pass1_ready`: waits for the in-flight DMA, counted in deadline_hits / sd_pi_wait) or in `stream_token_end`. The Engram
    stand-in runs at layer-pass 1 in every SD policy.
  * v5 additions (semantics fixed in docs/research_notes/2026-10-20_task_heldout_x5_v5_sd_hold_steady_v1.md, source not yet
    landed when this model was written): policy `hold` = deferred plus the hold armed in `stream_token_end` of the previous step
    BEFORE `chain_token_end()` retires pass 11, so load 6t+2 cannot issue until step t's SD job ends; at token start the job
    runs at once if no PI DMA is pending (reason 3 `tokstart_idle`), else the deferred service points. `_steady` mode: 4 timed
    tokens with head at positions 124..127, back to back, the chain running across them; `steady_ms` = mean of tokens 1, 2.

Usage:
  x5v6_phase_model_v3.py --calibrate          # print constants read from the v4 captures (and compare with CALIB)
  x5v6_phase_model_v3.py --validate           # 7 v4 cases, predicted vs measured (in-sample), (G, R) = (3, 2)
  x5v6_phase_model_v3.py --predict --json OUT # builds g3l2 g4l2 g3l3 g5l2 (F1344) x p5_steady, p5_sd8_hold_steady
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys
from pathlib import Path

TICKS_PER_MS = 46_875.0
STEPS = 128
SLOTS = 3
CAL_GROUPS, CAL_LOOPS = 3, 2                 # the x5 v4 captures the constants were read from
CAL_LAYERS = 2 * CAL_GROUPS
PASSES = CAL_PASSES = 2 * CAL_GROUPS * CAL_LOOPS
BUILDS = {"g3l2": (3, 2), "g4l2": (4, 2), "g3l3": (3, 3), "g5l2": (5, 2)}   # (G, R), all F1344
# SOL10 pre-intervention hold traces at token 126: first main-thread RSP_WAIT_END
# following the held PI L1 completion, NOT first callback before PI is idle.
# g3l2 hold capture 20261021-095649_s1_g3l2: L1 +29.474, callback +29.492.
# g4l2 hold capture 20261021-095932_s1_g4l2: L1 +29.700, callback +40.842
# (callback +29.339 is too early). g5l2 is extrapolated from g4 until tested.
# These are measured baseline callback PHASES, not SOL10 outcome measurements.
SOL10_RSP_POLL_PHASE_MS = {3: 29.492, 4: 40.842, 5: 40.842}
# SOL10 console (2026-10-22) falsified the fixed phase: the job runs at the first main-thread check after the held load's
# PI completion, and that completion sits 0.2-0.9 ms before the ~29.4 ms RSP callback, followed by an 11.4 ms callback-free
# stretch (epilogue, act, quant, FFN-down RSP wait). Rules 'rsp_callbacks' (the merged ROM: check after each rspq_wait) and
# 'stage_boundaries' (proposed: also check at each STAGE_BEG) use per-build MEASURED-PHYS check-point tables from the
# same build's hold traces (extract_sd_check_points_v1.py). 'v3_fixed' keeps the frozen d6bc9b1 behaviour.
SD_CHECK_POINTS = Path(__file__).resolve().parents[2] / "benchmarks/n64/heldout_x5_v6/sd_check_points_v1.json"
SD_CHECK_TABLE_BY_G = {3: "g3l2", 4: "g4l2", 5: "g5l2_real"}


def sd_check_table(name: str) -> dict:
    return json.loads(SD_CHECK_POINTS.read_text())["tables"][name]
STEADY_GAP_MS = 2.52                          # v5 F1344 untimed between-token harness gap (v5 results note), used by --predict


def schedule(groups: int, loops: int) -> list[tuple]:
    """layer-pass order: group g, loop r, layer l -> physical layer 2g+l; ring_pass_start's loop index is r."""
    return [(g, r, l) for g in range(groups) for r in range(loops) for l in range(2)]


ORDER = CAL_ORDER = schedule(CAL_GROUPS, CAL_LOOPS)
CAPTURES = "/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures"
WIDTHS = ("f1024", "f1344")
RULE_FRACTION = 0.015      # interval rule: point +/- max(2 x max in-sample |residual|, 1.5% of point)
S_ASOFT = 9                # e_stage id of the softmax stage (e2e_core.h stage enum), the stage whose loops run over n=pos+1


def last_pass_of_layer(layer: int, groups: int = CAL_GROUPS, loops: int = CAL_LOOPS) -> int:
    g, l = divmod(layer, 2)
    return schedule(groups, loops).index((g, loops - 1, l))


# --------------------------------------------------------------------------------------------------------------------
# Calibration: constants read from the v4 captures
# --------------------------------------------------------------------------------------------------------------------
def parse_trace(path: str) -> list[tuple]:
    out = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if r[0] == "t_ticks":
                continue
            out.append((int(r[0]) / TICKS_PER_MS, r[1], r[2], int(r[3]), r[4] if len(r) > 4 else ""))
    return out


def _index(ev: list[tuple]) -> dict:
    d: dict = {"pb": {}, "pe": {}, "fb": {}, "fe": {}, "iss": {}, "cmp": {}, "tb": None, "te": None, "jobs": [], "engram": [],
               "isr": [], "stage": []}
    open_stage: dict = {}
    isr_open = None
    for t, src, ty, a, det in ev:
        if ty == "PASS_BEG": d["pb"][a] = t
        elif ty == "PASS_END": d["pe"][a] = t
        elif ty == "FENCE_BEG": d["fb"][a] = t
        elif ty == "FENCE_END": d["fe"][a] = t
        elif ty == "PI_ISSUE": d["iss"][a] = (t, src)
        elif ty == "PI_COMPLETE": d["cmp"][a] = (t, src)
        elif ty == "TOKEN_BEG": d["tb"] = t
        elif ty == "TOKEN_END": d["te"] = t
        elif ty == "SD_JOB_BEG": open_stage["job"] = (t, a)
        elif ty == "SD_JOB_END": d["jobs"].append((open_stage["job"][1], t - open_stage["job"][0]))
        elif ty == "ENGRAM_BEG": open_stage["eng"] = t
        elif ty == "ENGRAM_END": d["engram"].append(t - open_stage["eng"])
        elif ty == "SD_PI_WAIT_BEG": d.setdefault("pi_wait_beg", t)
        elif ty == "SD_DEADLINE_HIT": d["deadline"] = t
        elif ty == "ISR_ENTER": isr_open = t
        elif ty == "ISR_EXIT" and isr_open is not None:
            d["isr"].append((isr_open, t)); isr_open = None
        elif ty == "STAGE_BEG": open_stage[("s", a)] = t
        elif ty == "STAGE_END" and ("s", a) in open_stage:
            d["stage"].append((a, open_stage.pop(("s", a)), t))
    return d


def _med(xs):
    return statistics.median(xs) if xs else None


def extract_trace_constants(path: str, pos: int = 127) -> dict:
    """Constants of one window trace: per-pass CPU (ISR time removed), prepare/fence/tail timings, DMA timings, ISR costs."""
    d = _index(parse_trace(path))
    tb = d["tb"]
    r: dict = {"first_fence_load": min(d["fb"])}
    cpu, asoft = [], []
    for p in range(CAL_PASSES):
        beg, end = d["pb"][p], d["pe"][p]
        isr_in = sum(x - e for e, x in d["isr"] if beg <= e <= end)
        cpu.append(end - beg - isr_in)
        asoft.append(sum(e - b for s, b, e in d["stage"] if s == S_ASOFT and beg <= b <= end))
    r["cpu_pass"], r["asoft_pass"] = cpu, asoft
    base = 6 * pos
    r["tok_pre0"] = d["fb"][base + 0] - tb
    rel, fnw, post, lag, prep1 = [], [], [], [], []
    for p in range(1, CAL_PASSES):
        g, rr, l = CAL_ORDER[p]
        gap = d["pb"][p] - d["pe"][p - 1]
        if rr == 1:
            prep1.append(gap)
            continue
        k = base + 2 * g + l
        rel.append(d["fb"][k] - d["pe"][p - 1])
        dur = d["fe"][k] - d["fb"][k]
        post.append(d["pb"][p] - d["fe"][k])
        if dur < 0.1:
            fnw.append(dur)
        else:
            lag.append(d["fe"][k] - d["cmp"][k][0])
    r["a_rel"], r["fence_nowait"], r["post_fence"] = _med(rel), _med(fnw), _med(post)
    post.append(d["pb"][0] - d["fe"][base])
    r["post_fence"] = _med(post)
    r["fence_lag"], r["prep_r1"] = _med(lag), _med(prep1)
    r["tail_head"] = d["te"] - d["pe"][CAL_PASSES - 1]
    ks = sorted(set(d["iss"]) & set(d["cmp"]))
    r["dma_ms"] = [d["cmp"][k][0] - d["iss"][k][0] for k in ks]
    r["issue_lat"] = [d["iss"][k + 1][0] - d["cmp"][k][0] for k in ks if k + 1 in d["iss"]]
    r["c_l2"] = d["cmp"][base + 2][0] - tb
    r["pe2"] = d["pe"][2] - tb
    r["c_l5"] = d["cmp"][base + 5][0] - tb
    r["token_ms"] = d["te"] - tb
    # ISR cost, classified by what the ISR did: completed a load (src isr) and/or issued the next one (src isr)
    ci, cn = [], []
    for e, x in d["isr"]:
        comp = any(s == "isr" and e <= t <= x for t, s in d["cmp"].values())
        iss = any(s == "isr" and e <= t <= x for t, s in d["iss"].values())
        if comp and iss: ci.append(x - e)
        elif comp: cn.append(x - e)
    r["isr_issue"], r["isr_noissue"] = ci, cn
    r["cpu_sum"] = sum(cpu)
    return r


def _telemetry_ms(cap: str) -> dict:
    out = {}
    with open(os.path.join(cap, "telemetry.txt")) as f:
        for line in f:
            if ",E2E_TOK," in line:
                kv = dict(x.split("=", 1) for x in line.strip().split(",")[2:] if "=" in x)
                out[kv["case"]] = int(kv["ticks"]) / TICKS_PER_MS
    return out


def _telemetry_sd(cap: str) -> dict:
    out = {}
    with open(os.path.join(cap, "telemetry.txt")) as f:
        for line in f:
            if ",X5_SD," in line:
                kv = dict(x.split("=", 1) for x in line.strip().split(",")[2:] if "=" in x)
                out[kv["case"]] = {"sd_pi_wait_ms": int(kv["sd_pi_wait_ticks"]) / TICKS_PER_MS,
                                   "deadline_hits": int(kv["deadline_hits"])}
    return out


def capture_dirs(root: str = CAPTURES, width: str | None = None) -> list[str]:
    caps = sorted(p for p in glob.glob(os.path.join(root, "2026*_s[0-9]_f*")) if os.path.isdir(os.path.join(p, "trace")))
    return [p for p in caps if width is None or p.endswith("_" + width)]


def calibrate(root: str = CAPTURES) -> dict:
    """Read every constant from the v4 captures. Median over the 3 sessions per width (arrays element-wise)."""
    out: dict = {"source": {"root": root, "files": "<session>_<width>/trace/{p5,p5_sd8_deferred,p5_sd8_tokstart}.csv + telemetry.txt"}}
    for w in WIDTHS:
        caps = capture_dirs(root, w)
        if len(caps) != 3:
            raise RuntimeError(f"expected 3 sessions for {w}, found {len(caps)} under {root}")
        p5 = [extract_trace_constants(os.path.join(c, "trace", "p5.csv")) for c in caps]
        sc = lambda key: _med([x[key] for x in p5])                      # noqa: E731
        arr = lambda key: [_med([x[key][i] for x in p5]) for i in range(CAL_PASSES)]  # noqa: E731
        flat = lambda key: [v for x in p5 for v in x[key]]               # noqa: E731
        K: dict = {
            "cpu_pass": arr("cpu_pass"), "asoft_pass": arr("asoft_pass"),
            "tok_pre0": sc("tok_pre0"), "a_rel": sc("a_rel"), "fence_nowait": sc("fence_nowait"),
            "post_fence": sc("post_fence"), "fence_lag": sc("fence_lag"), "prep_r1": sc("prep_r1"),
            "tail_head": sc("tail_head"), "dma_ms": _med(flat("dma_ms")), "issue_lat": _med(flat("issue_lat")),
            "isr_issue": _med(flat("isr_issue")), "isr_noissue": _med(flat("isr_noissue")),
            "p5_c_l2": sc("c_l2"), "p5_pe2": sc("pe2"), "p5_c_l5": sc("c_l5"), "p5_token_ms_trace": sc("token_ms"),
        }
        # per-policy L2 lead: TOKEN_BEG minus the L2 issue time = DMA time - its completion offset
        lead, sdc = {}, {}
        for pol in ("p5", "p5_sd8_deferred", "p5_sd8_tokstart"):
            tr = [extract_trace_constants(os.path.join(c, "trace", pol + ".csv")) for c in caps]
            lead[pol] = _med([K["dma_ms"] - x["c_l2"] for x in tr])
            K["trace_" + pol] = {"c_l2": _med([x["c_l2"] for x in tr]), "pe2": _med([x["pe2"] for x in tr]),
                                 "c_l5": _med([x["c_l5"] for x in tr]), "token_ms": _med([x["token_ms"] for x in tr])}
        # TOKEN_BEG - L2 issue = lead; the aux-poll stall ends at the previous load's completion, the ISR issues L2 issue_lat
        # later, so the CPU bookkeeping between the poll and TOKEN_BEG is issue_lat + lead (clipped at 0)
        K["post_poll_p5"] = max(0.0, K["issue_lat"] + lead["p5"])
        K["post_poll_deferred"] = max(0.0, K["issue_lat"] + lead["p5_sd8_deferred"])
        K["post_poll_tokstart"] = max(0.0, K["issue_lat"] + lead["p5_sd8_tokstart"])
        K["lead_raw"] = lead
        # SD job / Engram stand-in / SD start offset from the sd traces
        jobs: dict = {}
        eng, start = [], []
        for pol in ("p5_sd8_deferred", "p5_sd8_tokstart"):
            for c in caps:
                d = _index(parse_trace(os.path.join(c, "trace", pol + ".csv")))
                for why, dur in d["jobs"]:
                    jobs.setdefault(why, []).append(dur)
                eng += d["engram"]
                if pol == "p5_sd8_tokstart":
                    start.append(d["pi_wait_beg"] - d["tb"])
        K["sd_job"] = {str(k): _med(v) for k, v in sorted(jobs.items())}
        K["sd_job_reason_note"] = "0 tokstart (PI idle after quiesce), 2 forced at the pass-1 deadline"
        K["engram_ms"] = _med(eng)
        K["sd_start_ms"] = _med(start)
        out[w] = K
    # trace overhead from telemetry: F1024 p5 (traced) minus p5_notrace, per session
    ov = []
    for c in capture_dirs(root, "f1024"):
        t = _telemetry_ms(c)
        ov.append(t["p5"] - t["p5_notrace"])
    out["trace_overhead_ms"] = _med(ov)
    out["trace_overhead_per_session"] = ov
    return out


# --------------------------------------------------------------------------------------------------------------------
# Frozen constants (generated by `--calibrate --write-frozen`; the test recomputes them from the captures when present)
# --------------------------------------------------------------------------------------------------------------------
_CALIB_JSON = r'''{
 "f1024": {
  "a_rel": 0.016298666666671124,
  "asoft_pass": [
   4.157162666666666,
   4.045802666666667,
   4.205610666666658,
   4.048746666666659,
   4.05243733333333,
   4.074346666666685,
   4.064789333333351,
   4.140842666666657,
   4.06606933333336,
   4.052501333333339,
   4.06291200000004,
   4.085269333333315
  ],
  "cpu_pass": [
   34.40804266666667,
   34.04494933333333,
   32.580330666666654,
   32.53179733333333,
   34.27153066666665,
   34.19483733333334,
   32.590720000000005,
   32.65508266666669,
   34.356842666666694,
   34.017173333333346,
   32.42094933333334,
   32.46451200000001
  ],
  "dma_ms": 76.62924800000002,
  "engram_ms": 2.9609066666666592,
  "fence_lag": 0.03561600000000453,
  "fence_nowait": 0.008533333333332394,
  "isr_issue": 0.04245333333332724,
  "isr_noissue": 0.020992000000020994,
  "issue_lat": 0.019477333333341562,
  "lead_raw": {
   "p5": -0.049621333333320194,
   "p5_sd8_deferred": 0.2130773333333451,
   "p5_sd8_tokstart": 0.3326080000000218
  },
  "p5_c_l2": 76.67886933333334,
  "p5_c_l5": 333.263232,
  "p5_pe2": 103.22545066666667,
  "p5_token_ms_trace": 471.80371199999996,
  "post_fence": 0.7775893333333421,
  "post_poll_deferred": 0.23255466666668667,
  "post_poll_p5": 0.0,
  "post_poll_tokstart": 0.35208533333336334,
  "prep_r1": 0.02179200000000492,
  "sd_job": {
   "0": 6.706688,
   "2": 6.984362666666669
  },
  "sd_job_reason_note": "0 tokstart (PI idle after quiesce), 2 forced at the pass-1 deadline",
  "sd_start_ms": 0.018944,
  "tail_head": 38.80753066666665,
  "tok_pre0": 0.5814613333333333,
  "trace_p5": {
   "c_l2": 76.67886933333334,
   "c_l5": 333.263232,
   "pe2": 103.22545066666667,
   "token_ms": 471.80371199999996
  },
  "trace_p5_sd8_deferred": {
   "c_l2": 76.41617066666667,
   "c_l5": 383.6995626666667,
   "pe2": 153.67765333333332,
   "token_ms": 522.0712106666666
  },
  "trace_p5_sd8_tokstart": {
   "c_l2": 76.29664,
   "c_l5": 418.89745066666666,
   "pe2": 188.879744,
   "token_ms": 557.257024
  }
 },
 "f1344": {
  "a_rel": 0.015807999999992717,
  "asoft_pass": [
   4.112725333333334,
   4.2306773333333325,
   4.145728000000005,
   4.201514666666682,
   4.134549333333354,
   4.0685226666666665,
   4.12597333333332,
   4.067178666666678,
   4.076202666666688,
   4.039125333333345,
   4.083349333333331,
   4.066282666666666
  ],
  "cpu_pass": [
   40.14321066666667,
   40.10852266666667,
   38.22536533333333,
   38.244522666666654,
   40.16955733333333,
   39.91394133333333,
   38.20827733333334,
   38.317184,
   39.999487999999985,
   39.6715733333333,
   38.103935999999976,
   38.10235733333337
  ],
  "dma_ms": 93.39780266666666,
  "engram_ms": 2.88907733333334,
  "fence_lag": 0.029824000000004958,
  "fence_nowait": 0.008064000000047145,
  "isr_issue": 0.04132266666667306,
  "isr_noissue": 0.020768000000011,
  "issue_lat": 0.01996800000000576,
  "lead_raw": {
   "p5": -0.059605333333337285,
   "p5_sd8_deferred": 0.2488746666666657,
   "p5_sd8_tokstart": 0.3995946666666583
  },
  "p5_c_l2": 93.457408,
  "p5_c_l5": 400.93996799999996,
  "p5_pe2": 120.62517333333334,
  "p5_token_ms_trace": 556.179136,
  "post_fence": 0.7751680000000007,
  "post_poll_deferred": 0.26884266666667145,
  "post_poll_p5": 0.0,
  "post_poll_tokstart": 0.4195626666666641,
  "prep_r1": 0.02056533333332311,
  "sd_job": {
   "0": 6.737898666666666,
   "2": 6.9782399999999996
  },
  "sd_job_reason_note": "0 tokstart (PI idle after quiesce), 2 forced at the pass-1 deadline",
  "sd_start_ms": 0.017749333333333332,
  "tail_head": 38.54779733333339,
  "tok_pre0": 0.561152,
  "trace_p5": {
   "c_l2": 93.457408,
   "c_l5": 400.93996799999996,
   "pe2": 120.62517333333334,
   "token_ms": 556.179136
  },
  "trace_p5_sd8_deferred": {
   "c_l2": 93.148928,
   "c_l5": 462.221568,
   "pe2": 181.93083733333333,
   "token_ms": 617.4477226666667
  },
  "trace_p5_sd8_tokstart": {
   "c_l2": 92.998208,
   "c_l5": 503.25757866666663,
   "pe2": 222.92578133333333,
   "token_ms": 658.3848106666667
  }
 },
 "source": {
  "files": "<session>_<width>/trace/{p5,p5_sd8_deferred,p5_sd8_tokstart}.csv + telemetry.txt",
  "root": "/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures"
 },
 "trace_overhead_ms": 1.2022186666666812,
 "trace_overhead_per_session": [
  1.2722560000000271,
  1.170816000000002,
  1.2022186666666812
 ]
}'''
CALIB = json.loads(_CALIB_JSON) if not _CALIB_JSON.startswith("__") else {}


# --------------------------------------------------------------------------------------------------------------------
# Event-driven simulation
# --------------------------------------------------------------------------------------------------------------------
def pass_class_consts(K: dict, key: str, groups: int, loops: int, r2_class: str = "r1") -> list[float]:
    """Per-pass constants of `key` (cpu_pass / asoft_pass) for a (groups, loops) build.
    (3, 2): the calibrated per-index values (reproduces v2 exactly). Otherwise `cpu_pass_class(r, l)` = median over the 3 calibrated
    groups of the passes with that (r, l); loop r >= 1 uses the r = 1 value (HYPOTHESIS H-R2 for r = 2, H-G34 for groups 3-4).
    `r2_class="r0"` sweeps H-R2 by giving loops >= 2 the r = 0 value."""
    if (groups, loops) == (CAL_GROUPS, CAL_LOOPS):
        return list(K[key])
    return [cpu_pass_class(K, 0 if (r >= 2 and r2_class == "r0") else r, l, key) for (g, r, l) in schedule(groups, loops)]


def cpu_pass_class(K: dict, r: int, l: int, key: str = "cpu_pass") -> float:
    """Median over the 3 calibrated groups of the passes with loop class (r, l); r >= 1 uses the r = 1 value."""
    rr = min(r, CAL_LOOPS - 1)
    return statistics.median(K[key][CAL_ORDER.index((g, rr, l))] for g in range(CAL_GROUPS))


DEFAULT_OPT = {
    "traced": True,            # timed window carries the trace (all v5 cases); p5_notrace removes the trace overhead
    "isr_scale": 1.0,          # 0 -> ISR cost not charged to the CPU
    "quiesce_out_ms": 0.0,     # untimed x5_progress output at (i+1)%16 prefill steps (chain stopped meanwhile)
    "hold_at": "start",        # hold policy: run the job at token start when idle ('start') or only at deferred points ('deadline')
    "attn_scale": True,        # prefill steps scale the softmax stage by n/128 (n = pos+1 keys)
    "kappa_prefill": True,     # prefill is untraced: scale CPU by (1 - trace overhead / traced CPU sum)
    "post_poll_scale": 1.0,    # per-policy bookkeeping between the aux poll and TOKEN_BEG (measured, 0 for p5)
    "step_overhead_ms": 0.0,   # sample_heap + loop work between hook and the aux poll: not observable, assumed 0, swept
    "steady_poll_between": False,  # v5 steady loop calls sc64aux_poll between the timed tokens (spec says it does not)
    "dma_delta_ms": 0.0,
    "cpu_scale": 1.0,
    "steady_gap_ms": 0.0,      # untimed harness work between timed steady tokens (v5: 2.5 ms); PI keeps streaming meanwhile
    "r2_class": "r1",          # H-R2: loops >= 2 use the r = 1 CPU constant ('r0' = sweep)
    "job_variant": "own",      # 'own' = job time of the reason that fires; 'swap' = the other reason's time
    "sd_check_rule": "v3_fixed",   # p5_sd8_sched: 'v3_fixed' (frozen d6bc9b1), 'rsp_callbacks', 'stage_boundaries'
    "sd_check_table": None,    # check-point table name (default SD_CHECK_TABLE_BY_G[G])
    "l1_shift_ms": 0.0,        # move the check points earlier by this much = the held PI completion later (knife-edge sweep)
    "sd_check_map": "l1_shift",  # 'l1_shift' (02bf3f1): checks at TOKEN_BEG + c - l1_shift. 'cpu_scale' (CDB3 g5l2 console
                                 # 2026-10-22): checks are CPU events, mapped onto the SIM pass-0 CPU timeline by SIM/measured
                                 # pass-0 end; l1_shift delays only the held PI completion the job waits for
    "sd_job_ms": None,         # override every SD job reason with this time (same build's hold-trace median)
}


class Sim:
    def __init__(self, width: str, policy: str, mode: str, opt: dict | None = None, calib: dict | None = None,
                 groups: int = CAL_GROUPS, loops: int = CAL_LOOPS):
        c = calib if calib is not None else CALIB
        self.G, self.R = groups, loops
        self.LAYERS = 2 * groups
        self.PASSES = 2 * groups * loops
        self.LOADS = STEPS * self.LAYERS
        self.ORDER = schedule(groups, loops)
        self.K = c[width]
        self.ov = c["trace_overhead_ms"]
        self.policy, self.mode = policy, mode
        self.o = {**DEFAULT_OPT, **(opt or {})}
        self.sd = policy != "p5"
        self.timed = [127] if mode == "window" else [124, 125, 126, 127]
        self.first_timed = self.timed[0]
        self.t = 0.0
        self.inflight: tuple | None = None        # (k, issue_t, done_t)
        self.stopped = False
        self.hold = False
        self.sd_pending = False
        self.next_load = 0
        self.complete: dict[int, float] = {}
        self.issue: dict[int, float] = {}
        self.finished = [-1] * SLOTS
        self.prev = None                           # (load, is_last_pass)
        self.dma_log: list[tuple] = []
        self.job_log: list[tuple] = []             # (beg, end, why)
        self.events: list[tuple] = []              # (t, kind, arg) for structure tests
        self.recs: list[dict] = []
        K = self.K
        self.D = K["dma_ms"] + self.o["dma_delta_ms"]
        self.cpu_pass = pass_class_consts(K, "cpu_pass", groups, loops, self.o["r2_class"])
        self.asoft_pass = pass_class_consts(K, "asoft_pass", groups, loops, self.o["r2_class"])
        self.kappa = 1.0 - self.ov / sum(K["cpu_pass"]) if self.o["kappa_prefill"] else 1.0
        self.kappa_window = 1.0 if self.o["traced"] else self.kappa
        self.job_ms = {int(k): v for k, v in K["sd_job"].items()}
        # No v4 trace has a reason-1 job (inside the pass-0 fence loop) or a reason-3 job (v5 tokstart_idle). Reason 1 runs
        # with a DMA drained the same way as the forced job (2); reason 3 runs on an idle PI at token start like tokstart (0).
        self.job_ms.setdefault(1, self.job_ms[2])
        self.job_ms.setdefault(3, self.job_ms[0])
        if self.o["sd_job_ms"] is not None:
            self.job_ms = {k: float(self.o["sd_job_ms"]) for k in (0, 1, 2, 3)}
        self.checks: list[float] = []
        if self.o["sd_check_rule"] != "v3_fixed":
            tab = sd_check_table(self.o["sd_check_table"] or SD_CHECK_TABLE_BY_G[groups])
            self.checks = tab[{"rsp_callbacks": "rsp_callbacks_ms", "stage_boundaries": "stage_boundaries_ms"}[self.o["sd_check_rule"]]]
            self.check_pass0_end = tab["pass0_end_ms"]
        self.post_poll = {"p5": K["post_poll_p5"], "p5_sd8_deferred": K["post_poll_deferred"],
                          "p5_sd8_hold": K["post_poll_deferred"], "p5_sd8_sched": K["post_poll_deferred"], "p5_sd8_tokstart": K["post_poll_tokstart"]}[policy] \
            * self.o["post_poll_scale"]
        self.t_print: dict[int, float] = {}

    # ---- PI / chain ----
    def _slot_free(self, k: int) -> bool:
        return k < SLOTS or self.finished[k % SLOTS] >= k - SLOTS

    def _may_issue(self) -> bool:
        return (self.inflight is None and not self.stopped and not self.hold and self.next_load < self.LOADS
                and self._slot_free(self.next_load))

    def _issue(self, at: float) -> None:
        k = self.next_load
        self.inflight = (k, at, at + self.D)
        self.issue[k] = at
        self.next_load += 1
        self.events.append((at, "issue", k))

    def _complete(self, tc: float) -> float:
        """PI completion seen at tc (ISR). Returns the ISR CPU cost."""
        k, ti, _ = self.inflight
        self.complete[k] = tc
        self.dma_log.append((ti, tc))
        self.inflight = None
        self.events.append((tc, "complete", k))
        if self._may_issue():
            self._issue(tc + self.K["issue_lat"])
            return self.K["isr_issue"] * self.o["isr_scale"]
        return self.K["isr_noissue"] * self.o["isr_scale"]

    def run_cpu(self, dur: float) -> None:
        """CPU computes for dur ms; every PI completion inside the segment steals its ISR cost."""
        end = self.t + dur
        while self.inflight is not None and self.inflight[2] <= end:
            end += self._complete(self.inflight[2])
        self.t = end

    def sync(self) -> None:
        self.run_cpu(0.0)

    def poll_issue(self) -> None:
        self.sync()
        if self._may_issue():
            self._issue(self.t)

    def spin_until_idle(self) -> None:
        """CPU spins (no useful work) until the in-flight DMA completes; ISR cost is hidden in the spin."""
        self.sync()
        if self.inflight is not None:
            self.t = max(self.t, self.inflight[2])
            self._complete(self.inflight[2])

    def pass_start(self, loop: int, load: int) -> None:
        if self.prev is not None and self.prev[1]:
            s = self.prev[0] % SLOTS
            self.finished[s] = max(self.finished[s], self.prev[0])
        self.prev = (load, loop + 1 == self.R)
        self.poll_issue()

    def token_end_retire(self) -> None:
        if self.prev is not None and self.prev[1]:
            s = self.prev[0] % SLOTS
            self.finished[s] = max(self.finished[s], self.prev[0])
        self.prev = None
        self.poll_issue()

    # ---- SD ----
    def run_job(self, why: int) -> None:
        self.sync()
        assert self.inflight is None, "SD read during a PI DMA"
        dur = self.job_ms[why]
        if self.o["job_variant"] == "swap":
            dur = self.job_ms[0 if why in (2, 1) else 2]
        beg = self.t
        self.events.append((beg, "job_beg", why))
        self.t += dur
        self.job_log.append((beg, self.t, why))
        self.events.append((self.t, "job_end", why))
        self.sd_pending = False
        self.hold = False
        self.poll_issue()

    def forced_service(self, rec: dict, why: int = 2) -> None:
        """sd_service(true): wait for the in-flight DMA, then run the job."""
        self.sync()
        w0 = self.t
        self.spin_until_idle()
        rec["sd_pi_wait_ms"] += self.t - w0
        self.run_job(why)

    # ---- one decoder step ----
    def cpu_scale_pass(self, p: int, pos: int, timed: bool) -> float:
        K = self.K
        base = self.cpu_pass[p]
        if self.o["attn_scale"]:
            base -= self.asoft_pass[p] * (1.0 - (pos + 1) / 128.0)
        k = self.kappa_window if timed else self.kappa
        return base * k * self.o["cpu_scale"]

    def fence_wait(self, k: int, rec: dict) -> float:
        self.sync()
        w0 = self.t
        while True:
            c = self.complete.get(k)
            if c is not None and c <= self.t:
                break
            self.sync()
            if self.sd_pending and self.inflight is None:
                self.run_job(1)                          # sd_service(false) inside the fence loop
                continue
            if self.inflight is None:
                raise RuntimeError(f"deadlock waiting for load {k} at {self.t:.3f}")
            self.t = self.inflight[2]
            self._complete(self.t)
        waited = self.t - w0
        if waited > 1e-9 or (c is not None and c > w0):
            fence_end = max(self.t, c + self.K["fence_lag"])
        else:
            fence_end = w0 + self.K["fence_nowait"]
        self.t = fence_end
        return waited

    def step(self, pos: int) -> dict:
        K = self.K
        timed = pos in self.timed
        head = timed
        rec: dict = {"pos": pos, "t0": self.t, "sd_pi_wait_ms": 0.0, "deadline_hits": 0, "waits_ms": [0.0] * self.LAYERS,
                     "pass_end": [], "pass_beg": []}
        if self.sd:
            self.run_cpu(K["sd_start_ms"])
            if self.policy == "p5_sd8_tokstart":
                self.stopped = True
                w0 = self.t
                self.spin_until_idle()
                rec["sd_pi_wait_ms"] += self.t - w0
                self.run_job(0)
                self.stopped = False
                self.poll_issue()
            else:
                self.sd_pending = True
                self.hold = True                          # deferred; hold: already armed in the previous token_end (step 0 here)
                if self.policy in ("p5_sd8_hold", "p5_sd8_sched") and self.o["hold_at"] == "start":
                    self.sync()
                    if self.inflight is None:
                        self.run_job(0)                   # reason 3 tokstart_idle: PI idle, no wait, job time as the idle tokstart job
        for p, (g, r, l) in enumerate(self.ORDER):
            if p == 0:
                self.run_cpu(K["tok_pre0"])
            else:
                rec["pass_end"].append(self.t - rec["t0"])
                if p == 1 and self.sd:
                    if self.sd_pending:                   # sd_pass1_ready: deadline
                        rec["deadline_hits"] += 1
                        self.events.append((self.t, "deadline", pos))
                        self.forced_service(rec)
                    self.events.append((self.t, "engram_beg", pos))
                    self.run_cpu(K["engram_ms"])
                self.run_cpu(K["a_rel"])
            layer = 2 * g + l
            load = pos * self.LAYERS + layer
            self.pass_start(r, load)
            if r == 0:
                w = self.fence_wait(load, rec)
                if w > 0.1:
                    rec["waits_ms"][layer] = w
                self.run_cpu(K["post_fence"])
            else:
                self.run_cpu(K["prep_r1"] - K["a_rel"])
            rec["pass_beg"].append(self.t - rec["t0"])
            cpu_dur = self.cpu_scale_pass(p, pos, timed)
            if p == 0 and self.policy == "p5_sd8_sched" and self.sd_pending and self.checks:
                # First pass-0 check point at which the held load has completed runs the job (reason 1); later points
                # and the pass-1 deadline are unchanged. Check points are MEASURED-PHYS offsets from TOKEN_BEG.
                left = cpu_dur
                cpu_map = self.o["sd_check_map"] == "cpu_scale"
                scale = (self.t + cpu_dur - rec["t0"]) / self.check_pass0_end if cpu_map else 1.0
                for c in self.checks:
                    at = rec["t0"] + c * scale - (0.0 if cpu_map else self.o["l1_shift_ms"])
                    if at - self.t > left:
                        break
                    step = max(0.0, at - self.t)
                    self.run_cpu(step)
                    left -= step
                    self.sync()
                    held_done = not cpu_map or (self.complete and max(self.complete.values()) + self.o["l1_shift_ms"] <= self.t)
                    if self.sd_pending and self.inflight is None and self.hold and held_done:
                        self.run_job(1)
                        break
                self.run_cpu(left)
            elif p == 0 and self.policy == "p5_sd8_sched" and self.sd_pending:
                # The first eligible RSP wait completion is observed in the
                # pre-intervention trace. Run useful CPU work until that poll.
                # SD occupies a PI-idle, ISR-held bus; remaining CPU continues.
                phase = SOL10_RSP_POLL_PHASE_MS[self.G] + self.o.get("rsp_phase_shift_ms", 0.0)
                before = max(0.0, min(cpu_dur, rec["t0"] + phase - self.t))
                self.run_cpu(before)
                self.sync()
                if self.sd_pending and self.inflight is None and self.hold:
                    self.run_job(1)
                self.run_cpu(cpu_dur - before)
            else:
                self.run_cpu(cpu_dur)
        rec["pass_end"].append(self.t - rec["t0"])
        # stream_token_end
        if self.policy in ("p5_sd8_hold", "p5_sd8_sched") and pos + 1 < STEPS:
            self.hold = True                              # armed before chain_token_end retires pass 11
        self.run_cpu(K["a_rel"])
        if self.sd_pending:
            self.forced_service(rec)
            if self.policy in ("p5_sd8_hold", "p5_sd8_sched") and pos + 1 < STEPS:
                self.hold = True
        self.events.append((self.t, "token_end_hook", pos))
        self.token_end_retire()
        if head:
            self.run_cpu(K["tail_head"] - K["a_rel"])
        rec["t_end"] = self.t
        rec["ms"] = self.t - rec["t0"]
        return rec

    def aux_poll_stall(self) -> None:
        """sample_heap + sc64aux_poll at the end of a prefill loop iteration: the PI-bus io_read blocks until the PI is idle."""
        self.t += self.o["step_overhead_ms"]
        self.spin_until_idle()
        self.t += self.post_poll
        self.sync()

    def run(self) -> list[dict]:
        for pos in range(STEPS):
            rec = self.step(pos)
            if pos in self.timed:
                self.recs.append(rec)
            if pos == STEPS - 1:
                break
            if pos in self.timed:                         # steady windows run back to back
                if self.o["steady_poll_between"]:
                    self.aux_poll_stall()
                self.run_cpu(self.o["steady_gap_ms"])
                continue
            if (pos + 1) % 16 == 0:                       # quiesce: stop, drain, untimed output, resume
                self.stopped = True
                self.spin_until_idle()
                self.t_print[pos + 1] = self.t
                self.t += self.o["quiesce_out_ms"]
                self.stopped = False
                self.poll_issue()
            self.aux_poll_stall()
        self._finish()
        return self.recs

    def _finish(self) -> None:
        for rec in self.recs:
            t0, t1 = rec["t0"], rec["t_end"]
            tot = max(t1 - t0, 1e-9)
            dma = sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in self.dma_log)
            sd = sum(max(0.0, min(b, t1) - max(a, t0)) for a, b, _ in self.job_log)
            rec["pi_busy_pct"] = 100.0 * dma / tot
            rec["pi_busy_incl_sd_pct"] = 100.0 * (dma + sd) / tot
            k2 = rec["pos"] * self.LAYERS
            rec["c_l2_ms"] = self.complete[k2 + 2] - t0
            rec["pe2_ms"] = rec["pass_end"][2]
            rec["c_last_ms"] = rec["c_l5_ms"] = self.complete[k2 + self.LAYERS - 1] - t0
            wait = sum(rec["waits_ms"]) + rec["sd_pi_wait_ms"]
            rec["cpu_wait_ms"] = wait
            # binding resource: the one with less idle time inside the token (CPU idle = waiting on the PI; PI idle = no DMA, no SD)
            cpu_idle = wait / tot
            pi_idle = 1.0 - rec["pi_busy_incl_sd_pct"] / 100.0
            rec["binding"] = "PI" if cpu_idle > pi_idle else "CPU"


def simulate(width: str, policy: str, mode: str = "window", opt: dict | None = None, calib: dict | None = None,
             groups: int = CAL_GROUPS, loops: int = CAL_LOOPS) -> dict:
    s = Sim(width, policy, mode, opt, calib, groups, loops)
    recs = s.run()
    out = {"tokens": recs}
    if mode == "steady":
        out["steady_ms"] = statistics.mean([recs[1]["ms"], recs[2]["ms"]])
        out["periods_ms"] = [b["t0"] - a["t0"] for a, b in zip(recs, recs[1:])]      # TOKEN_BEG -> next TOKEN_BEG
        out["wall_period_ms"] = statistics.mean(out["periods_ms"][1:3])            # mean of periods 1-2 (v5 results note)
    else:
        out["steady_ms"] = None
    out["_sim"] = s
    return out


def point_ms(res: dict) -> float:
    return res["tokens"][-1]["ms"] if res["steady_ms"] is None else res["steady_ms"]


# --------------------------------------------------------------------------------------------------------------------
# Validation against the v4 captures (in-sample)
# --------------------------------------------------------------------------------------------------------------------
V4_CASES = [("f1024", "p5", "p5", {}), ("f1024", "p5_notrace", "p5", {"traced": False}),
            ("f1024", "p5_sd8_tokstart", "p5_sd8_tokstart", {}), ("f1024", "p5_sd8_deferred", "p5_sd8_deferred", {}),
            ("f1344", "p5", "p5", {}), ("f1344", "p5_sd8_tokstart", "p5_sd8_tokstart", {}),
            ("f1344", "p5_sd8_deferred", "p5_sd8_deferred", {})]
V4_TABLE = {"f1024": (76.68, 103.2, 333.3), "f1344": (93.5, 120.6, 400.9)}   # results note "What the trace shows" (p5)


def measured_v4(root: str = CAPTURES) -> dict:
    out: dict = {}
    for w in WIDTHS:
        caps = capture_dirs(root, w)
        tel = [_telemetry_ms(c) for c in caps]
        sdt = [_telemetry_sd(c) for c in caps]
        for case in {c for t in tel for c in t}:
            vals = [t[case] for t in tel if case in t]
            out[(w, case)] = {"ms": statistics.median(vals), "sessions_ms": vals}
            sv = [s[case] for s in sdt if case in s]
            if sv:
                out[(w, case)]["sd_pi_wait_ms"] = statistics.median([x["sd_pi_wait_ms"] for x in sv])
                out[(w, case)]["deadline_hits"] = [x["deadline_hits"] for x in sv]
    return out


def measured_prefill_blocks(root: str = CAPTURES) -> dict:
    """Wall ms per prefill step in each 16-step block from the X5P progress lines of guest_usb.log (not a calibration input).
    Block b covers steps 16(b+1)..16(b+2)-1 (pass=16 -> pass=32, ...); the last block (112 -> 128) holds the decoded token
    and is excluded. Median over the 3 sessions."""
    out: dict = {}
    for w in WIDTHS:
        per_case: dict = {}
        for cap in capture_dirs(root, w):
            rows: dict = {}
            with open(os.path.join(cap, "guest_usb.log"), errors="ignore") as f:
                for line in f:
                    m = re.search(r"X5P,case=(\w+),rep=0,pass=(\d+),ticks=(\d+)", line)
                    if m:
                        rows.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3))))
            for case, r in rows.items():
                blocks = [((b[1] - a[1]) % 2 ** 32) / TICKS_PER_MS / 16.0 for a, b in zip(r, r[1:]) if b[0] <= 112]
                per_case.setdefault(case, []).append(blocks)
        for case, sess in per_case.items():
            out[(w, case)] = [statistics.median(x) for x in zip(*sess)]
    return out


def predicted_prefill_blocks(width: str, policy: str, calib: dict | None = None) -> list[float]:
    s = Sim(width, policy, "window", None, calib)
    s.run()
    tp = s.t_print
    return [(tp[32 + 16 * b] - tp[16 + 16 * b]) / 16.0 for b in range(6)]


def validate(calib: dict | None = None, root: str = CAPTURES) -> dict:
    meas = measured_v4(root)
    rows = []
    for w, case, pol, opt in V4_CASES:
        res = simulate(w, pol, "window", opt, calib)
        rec = res["tokens"][0]
        m = meas[(w, case)]
        row = {"width": w, "case": case, "pred_ms": rec["ms"], "meas_ms": m["ms"], "resid_pct": 100.0 * (rec["ms"] - m["ms"]) / m["ms"],
               "pred_c_l2": rec["c_l2_ms"], "pred_pe2": rec["pe2_ms"], "pred_c_l5": rec["c_l5_ms"],
               "pred_sd_pi_wait_ms": rec["sd_pi_wait_ms"], "pred_deadline_hits": rec["deadline_hits"]}
        if "sd_pi_wait_ms" in m:
            row["meas_sd_pi_wait_ms"], row["meas_deadline_hits"] = m["sd_pi_wait_ms"], m["deadline_hits"]
        key = {"p5": "trace_p5", "p5_sd8_deferred": "trace_p5_sd8_deferred", "p5_sd8_tokstart": "trace_p5_sd8_tokstart"}.get(case)
        if key:
            t = (calib or CALIB)[w][key]
            row.update({"meas_c_l2": t["c_l2"], "meas_pe2": t["pe2"], "meas_c_l5": t["c_l5"]})
        if case == "p5":
            row["table"] = V4_TABLE[w]
        rows.append(row)
    blocks = []
    mb = measured_prefill_blocks(root)
    for w, case, pol, opt in V4_CASES:
        if case == "p5_notrace" or (w, case) not in mb:
            continue
        pred = predicted_prefill_blocks(w, pol, calib)
        meas = mb[(w, case)][:6]
        blocks.append({"width": w, "case": case, "pred_ms_per_step": pred, "meas_ms_per_step": meas,
                       "max_abs_diff_ms": max(abs(a - b) for a, b in zip(pred, meas))})
    return {"rows": rows, "max_abs_resid_pct": max(abs(r["resid_pct"]) for r in rows), "prefill_blocks": blocks}


# --------------------------------------------------------------------------------------------------------------------
# Prediction with the fixed interval rule and a structural sweep
# --------------------------------------------------------------------------------------------------------------------
V5_POLICIES = [("p5", "p5", "window"), ("p5_sd8_deferred", "p5_sd8_deferred", "window"), ("p5_sd8_hold", "p5_sd8_hold", "window"),
               ("p5_steady", "p5", "steady"), ("p5_sd8_deferred_steady", "p5_sd8_deferred", "steady"),
               ("p5_sd8_hold_steady", "p5_sd8_hold", "steady")]
SWEEPS = [
    ("hold_job_at_pass1_deadline", {"hold_at": "deadline"}),                 # hold policy only
    ("quiesce_out_ms=20", {"quiesce_out_ms": 20.0}),                        # steady entry phase after the last quiesce
    ("quiesce_out_ms=80", {"quiesce_out_ms": 80.0}),
    ("isr_cost=0", {"isr_scale": 0.0}),
    ("isr_cost=2x", {"isr_scale": 2.0}),
    ("post_poll=0", {"post_poll_scale": 0.0}),
    ("post_poll=2x", {"post_poll_scale": 2.0}),
    ("step_overhead=2ms", {"step_overhead_ms": 2.0}),
    ("step_overhead=10ms", {"step_overhead_ms": 10.0}),
    ("steady_poll_between_tokens", {"steady_poll_between": True}),
    ("prefill_attn_unscaled", {"attn_scale": False}),
    ("prefill_untraced_factor_off", {"kappa_prefill": False}),
    ("dma_ms=-0.1", {"dma_delta_ms": -0.1}),
    ("dma_ms=+0.1", {"dma_delta_ms": 0.1}),
    ("cpu_scale=0.99", {"cpu_scale": 0.99}),
    ("cpu_scale=1.01", {"cpu_scale": 1.01}),
    ("sd_job_time_swapped", {"job_variant": "swap"}),
]


def _token_summary(rec: dict) -> dict:
    return {"ms": rec["ms"], "deadline_hits": rec["deadline_hits"], "sd_pi_wait_ms": rec["sd_pi_wait_ms"],
            "pi_busy_pct": rec["pi_busy_pct"], "pi_busy_incl_sd_pct": rec["pi_busy_incl_sd_pct"], "binding": rec["binding"],
            "cpu_wait_ms": rec["cpu_wait_ms"], "c_l2_ms": rec["c_l2_ms"], "pass2_end_ms": rec["pe2_ms"], "c_l5_ms": rec["c_l5_ms"],
            "c_last_ms": rec["c_last_ms"]}


EXTENDED_SWEEPS = [("hyp_loop2_uses_r0_cpu", {"r2_class": "r0"}),            # H-R2
                   ("steady_gap_ms=0", {"steady_gap_ms": 0.0}),              # H-GAP
                   ("steady_gap_ms=2x", {"steady_gap_ms": 2 * STEADY_GAP_MS})]
CASES = [("p5_steady", "p5", "steady"), ("p5_sd8_hold_steady", "p5_sd8_hold", "steady")]


def predict_case(width: str, pol: str, mode: str, half_resid_pct: float, calib: dict | None = None,
                 groups: int = CAL_GROUPS, loops: int = CAL_LOOPS, gap_ms: float = 0.0, extended: bool = False) -> dict:
    """One case with v2's interval rule (point +/- max(2 x max in-sample |resid|, 1.5%), widened to cover every sweep)."""
    base_opt = {"steady_gap_ms": gap_ms} if gap_ms else {}
    base = simulate(width, pol, mode, base_opt or None, calib, groups, loops)
    sweeps = {}
    for sn, ov in SWEEPS + (EXTENDED_SWEEPS if extended else []):
        if sn == "hold_job_at_pass1_deadline" and pol != "p5_sd8_hold":
            continue
        if extended and sn == "steady_poll_between_tokens":
            continue          # settled by v5: no aux poll between timed tokens, the gap is 2.5 ms of harness work
        r = simulate(width, pol, mode, {**base_opt, **ov}, calib, groups, loops)
        sweeps[sn] = {"point_ms": point_ms(r), "tokens_ms": [t["ms"] for t in r["tokens"]]}
        if mode == "steady":
            sweeps[sn]["wall_period_ms"] = r["wall_period_ms"]

    def interval(point: float, key) -> list[float]:
        half = max(2.0 * half_resid_pct / 100.0 * point, RULE_FRACTION * point)
        vals = [key(s) for s in sweeps.values()]
        return [min([point - half] + vals), max([point + half] + vals)]

    toks = []
    for j, rec in enumerate(base["tokens"]):
        s = _token_summary(rec)
        s["interval_ms"] = interval(rec["ms"], lambda sw, j=j: sw["tokens_ms"][j])
        toks.append(s)
    case = {"width": width, "mode": mode, "policy": pol, "tokens": toks}
    pt = point_ms(base)
    case["point_ms"] = pt
    if mode == "steady":
        case["steady_ms"] = {"point": pt, "interval": interval(pt, lambda sw: sw["point_ms"])}
        case["wall_period_ms"] = {"point": base["wall_period_ms"], "periods_ms": base["periods_ms"],
                                  "interval": interval(base["wall_period_ms"], lambda sw: sw["wall_period_ms"])}
    else:
        case["interval_ms"] = toks[0]["interval_ms"]
    case["sweep"] = sweeps
    return case


def build_hypotheses(groups: int, loops: int) -> list[str]:
    h = ["H-GAP: 2.52 ms between-token harness gap taken from X5 v5 (F1344), assumed independent of G, R",
         "H-DMA: DMA time per layer, ISR and issue latencies independent of G and R (same layer size)",
         "H-SD: SD job and Engram stand-in times as in v4/v5"]
    if (groups, loops) != (CAL_GROUPS, CAL_LOOPS):
        h.insert(0, "per-pass CPU = cpu_pass_class(r, l): median over the 3 calibrated groups, r >= 1 uses the r = 1 value; "
                    "the 3x2 per-index values are not reused")
    if loops > 2:
        h.insert(0, "H-R2: loop r = 2 passes use the r = 1 CPU constant (calibration has r = 0, 1 only)")
    if groups > 3:
        h.insert(0, "H-G34: groups 3-4 use the 3-group median CPU constants (never measured)")
    if loops > 2 or groups > 3:
        h.append("H-PREP: prep_r1 (pass bookkeeping) applies to r = 2 and groups 3-4")
    return h


def predict(calib: dict | None = None, half_resid_pct: float | None = None) -> dict:
    """X5 v6 predictions: builds g3l2 g4l2 g3l3 g5l2 (F1344) x p5_steady, p5_sd8_hold_steady."""
    if half_resid_pct is None:
        half_resid_pct = validate(calib)["max_abs_resid_pct"]
    w = "f1344"
    out: dict = {"label": "ANALYTIC (hand schedule model v3 = v2 generalized to G x R, in-sample calibrated on X5 v4 traces; "
                          "not the SIM, not a measurement; frozen before any v6 console run)",
                 "interval_rule": {"half_width": "max(2 x largest |in-sample residual| over the 7 validated v4 cases, 1.5% of point), "
                                                 "widened to cover every sweep entry (as v2)",
                                   "largest_abs_resid_pct": half_resid_pct, "rule_fraction": RULE_FRACTION,
                                   "widened_to_cover": [n for n, _ in SWEEPS + EXTENDED_SWEEPS if n != "steady_poll_between_tokens"],
                                   "dropped_sweep": "steady_poll_between_tokens (v5 measured: no aux poll between timed tokens; the 2.52 ms gap is modelled instead)"},
                 "steady_gap_ms": STEADY_GAP_MS,
                 "calibration_in_sample": CALIB,
                 "validation_in_sample": validate(calib),
                 "notes": [
                     "ANALYTIC. Calibrated in-sample on the X5 v4 captures (3 groups x 2 loops); every non-(3,2) build is an extrapolation "
                     "in G or R, see each build's `hypotheses`.",
                     "point_ms / steady_ms = timed window mean of tokens 1-2 (TOKEN_BEG -> TOKEN_END); wall_period_ms = TOKEN_BEG -> next "
                     "TOKEN_BEG, mean of periods 1-2, includes the 2.52 ms untimed harness gap (PI streams during it). Decision numbers use "
                     "the wall period (v5 results note).",
                     "bound: the binding resource of tokens 1-2 (the less-idle one); pi_bound_floor_ms = 2G x dma_ms is the PI-only lower "
                     "bound of the period.",
                     "SD job time for reason 1 (pass-0 fence loop) has no v4 sample (uses the forced time); sweep sd_job_time_swapped covers it.",
                     "ring_cr (polled ring) is not modelled."],
                 "builds": {}, "cases": {}}
    dma = CALIB[w]["dma_ms"]
    for bname, (G, R) in BUILDS.items():
        out["builds"][bname] = {"groups": G, "loops": R, "layers": 2 * G, "passes": 2 * G * R, "width": w,
                                "pi_bound_floor_ms": 2 * G * dma, "hypotheses": build_hypotheses(G, R)}
        for name, pol, mode in CASES:
            case = predict_case(w, pol, mode, half_resid_pct, calib, G, R, STEADY_GAP_MS, extended=True)
            toks = case["tokens"]
            case["build"] = bname
            case["deadline_hits"] = [t["deadline_hits"] for t in toks]
            case["pi_busy_fraction"] = [t["pi_busy_pct"] / 100.0 for t in toks]
            case["pi_busy_incl_sd_fraction"] = [t["pi_busy_incl_sd_pct"] / 100.0 for t in toks]
            case["bound"] = "PI-bound" if all(t["binding"] == "PI" for t in toks[1:3]) else "compute-bound"
            case["tokens_per_s_at_wall_period"] = 1000.0 / case["wall_period_ms"]["point"]
            out["cases"][f"{bname}_{name}"] = case
    return out


# --------------------------------------------------------------------------------------------------------------------
def _fmt_validate(v: dict) -> str:
    lines = ["ANALYTIC phase model v3 - IN-SAMPLE validation on the 7 v4 cases (constants were read from these captures)",
             f"{'case':28s} {'pred':>8s} {'meas':>8s} {'resid%':>7s}  L2cmp pred/meas  pass2end pred/meas  L5cmp pred/meas  sd_wait pred/meas hits"]
    for r in v["rows"]:
        m = lambda k: f"{r[k]:7.2f}" if k in r else "    n/a"                    # noqa: E731
        lines.append(f"{r['width'] + ' ' + r['case']:28s} {r['pred_ms']:8.3f} {r['meas_ms']:8.3f} {r['resid_pct']:+7.2f}  "
                     f"{r['pred_c_l2']:7.2f}/{m('meas_c_l2')}  {r['pred_pe2']:7.2f}/{m('meas_pe2')}  {r['pred_c_l5']:7.2f}/{m('meas_c_l5')}  "
                     f"{r['pred_sd_pi_wait_ms']:6.1f}/{r.get('meas_sd_pi_wait_ms', float('nan')):6.1f}  "
                     f"{r['pred_deadline_hits']}/{r.get('meas_deadline_hits', '-')}")
        if "table" in r:
            lines.append(f"{'':28s} results-note table (p5): L2 {r['table'][0]}  pass-2 end = L3 issue {r['table'][1]}  L5 {r['table'][2]}")
    lines.append("prefill wall time per step, 16-step blocks 16->32 .. 96->112 (X5P progress lines; NOT a calibration input; includes the "
                 "debugf print of each block):")
    for b in v["prefill_blocks"]:
        lines.append(f"  {b['width'] + ' ' + b['case']:26s} pred " + " ".join(f"{x:6.1f}" for x in b["pred_ms_per_step"]) +
                     "\n" + f"  {'':26s} meas " + " ".join(f"{x:6.1f}" for x in b["meas_ms_per_step"]) +
                     f"   max |diff| {b['max_abs_diff_ms']:.2f} ms")
    lines.append(f"largest |residual| over the 7 cases: {v['max_abs_resid_pct']:.3f}%   (ring_cr skipped: polled ring, no P5 chain; "
                 f"v1/v4 chain rules do not apply to it)")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--write-frozen", action="store_true", help="with --calibrate: write the constants into this file's _CALIB_JSON")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--json", help="output path for --predict")
    a = ap.parse_args(argv)
    if a.calibrate:
        c = calibrate()
        txt = json.dumps(c, indent=1, sort_keys=True)
        if a.write_frozen:
            src = open(__file__).read()
            new = re.sub(r"_CALIB_JSON = r'''.*?'''", lambda m: "_CALIB_JSON = r'''" + txt + "'''", src, count=1, flags=re.S)
            open(__file__, "w").write(new)
        print(txt)
    if a.validate:
        print(_fmt_validate(validate()))
    if a.predict:
        res = predict()
        txt = json.dumps(res, indent=1, sort_keys=True)
        if a.json:
            with open(a.json, "w") as f:
                f.write(txt + "\n")
        print(f"{'build case':32s} {'timed':>8s} {'wall':>8s}  wall interval          bound          PI busy t1/t2  deadline_hits")
        for k, c in res["cases"].items():
            iv = c["wall_period_ms"]["interval"]
            pb = c["pi_busy_fraction"]
            print(f"{k:32s} {c['point_ms']:8.2f} {c['wall_period_ms']['point']:8.2f}  [{iv[0]:7.2f}, {iv[1]:7.2f}]  "
                  f"{c['bound']:13s}  {pb[1]:.3f}/{pb[2]:.3f}    {c['deadline_hits']}")
    if not (a.calibrate or a.validate or a.predict):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
