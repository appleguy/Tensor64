"""Held-out-safe calibration: accepts ONLY p5_steady or p5_sd8_hold_steady.

Every duration is derived from the three permitted traces. Measured CPU/PI
issue timestamps are NEVER attached to the emitted program, only the control
flow sequence. A per-static-instruction median preserves GEMV geometry and
stage variation that a single globally-pooled median would erase.
"""
from __future__ import annotations
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from .trace import TICKS_HZ, TraceError
from .calibration_inputs import calibration_csv

CAP_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_stage_boundary")
SESSIONS = (
    "20261022T155408Z_g5l2_stage_s1",
    "20261022T160240Z_g5l2_stage_s2_attempt1",
    "20261022T161111Z_g5l2_stage_s3_attempt1",
)
ALLOWED = ("p5_steady", "p5_sd8_hold_steady")
STRIP = {"PI_ISSUE", "PI_COMPLETE", "SLOT"}
WAIT_TYPES = {("RSP_WAIT_BEG", "RSP_WAIT_END"), ("FENCE_BEG", "FENCE_END")}
SD_INSIDE = {"SD_JOB_BEG", "SD_JOB_END", "SD_READ_BEG", "SD_READ_END",
             "CACHE_BEG", "CACHE_END"}
THRESHOLD = 10_000  # 213.33us: RSP_WAIT_END-BEG > threshold = genuine blocking.

@dataclass(frozen=True)
class Instruction:
    kind: str
    arg: int
    delay: int
    detail: str
    ordinal: int
    category: str = "cpu_unattributed_gaps"

@dataclass
class Calibration:
    case: str
    program: list[Instruction]
    rsp_ticks: dict[int, int]
    rsp_kind_stats: dict[str, dict]
    pi_ticks: dict[int, int]
    pi_stats: dict[int, dict]
    sd_ticks: int
    sd_stats: dict
    isr_ticks: int
    isr_stats: dict
    fence_overhead: int
    cpu_work_ticks: int
    cpu_gap_ticks: int
    cache_stats: dict
    stage_stats: dict
    observed_periods: list[int]
    input_paths: list[str]
    cpu_stage_work_ticks: int = 0
    cpu_cache_work_ticks: int = 0
    unattributed_cpu_gap_ticks: int = 0
    stage_cpu_stats: dict = field(default_factory=dict)
    rsp_upper_bound_ids: list[int] = field(default_factory=list)
    initial_pi_residual_ticks: int = 0

def _read(path):
    with path.open(newline="",encoding="utf8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or list(rows[0]) != ["t_ticks","engine_src","type","arg","detail"]:
        raise TraceError(f"unexpected trace schema: {path}")
    return [{"tick":int(r["t_ticks"]),"src":r["engine_src"],
             "kind":r["type"],"arg":int(r["arg"]),
             "detail":r["detail"]} for r in rows]

def permitted_rows(case, capture_root=CAP_ROOT, sessions=SESSIONS):
    if case not in ALLOWED:
        raise ValueError("calibration forbids scheduled or A2 captures")
    paths = [Path(capture_root) / s / "trace" / (case+".csv") for s in sessions]
    return paths, [_read(calibration_csv(p)) for p in paths]

def _stat(values):
    xs = sorted(values)
    if not xs:
        return {"n":0,"median_ticks":None}
    return {"n":len(xs),"median_ticks":round(median(xs)),
            "p10_ticks":xs[len(xs)//10],
            "p90_ticks":xs[min(len(xs)-1, (9*len(xs))//10)],
            "min_ticks":xs[0],"max_ticks":xs[-1]}

def intervals(rows, begin, end, key=lambda r:r["arg"]):
    pending=defaultdict(list)
    out=[]
    for row in rows:
        if row["kind"]==begin:pending[key(row)].append(row)
        elif row["kind"]==end:
            k=key(row)
            if pending[k]:
                prev=pending[k].pop()
                out.append((prev,row,row["tick"]-prev["tick"]))
    return out

def _isr_spans(rows):
    return [(a["tick"],b["tick"],any(x["kind"]=="PI_COMPLETE"
             for x in rows if a["tick"]<=x["tick"]<=b["tick"] and x["src"]=="isr"))
            for a,b,_ in intervals(rows,"ISR_ENTER","ISR_EXIT")]

def _irq_overlap(spans,a,b):
    return sum(max(0,min(e,b)-max(s,a)) for s,e,_ in spans)

def _main_sequence(rows):
    spans=_isr_spans(rows)
    main=[r for r in rows if r["src"]=="main" and r["kind"] not in STRIP]
    merged=[]
    # Reduce the synchronous SD service to one blocking step, ignoring internal
    # read/cache markers and using its measured duration as the SD calibration.
    service=0
    for r in main:
        if r["kind"]=="SD_JOB_BEG":
            if service:raise TraceError("nested SD job")
            service=1
            merged.append(r)
        elif r["kind"]=="SD_JOB_END":
            service=0
            # The earlier begin marker stands for the full SD service.
            merged.append(r)
        elif service:
            continue
        else:
            merged.append(r)
    if service:raise TraceError("unterminated SD job")
    code=[]
    cpu_sum=0
    gap_sum=0
    for i,r in enumerate(merged):
        if i==0:
            delay=0
        else:
            a=merged[i-1]
            delay=r["tick"]-a["tick"]
            if (a["kind"],r["kind"]) in WAIT_TYPES or (a["kind"],r["kind"])==("SD_JOB_BEG","SD_JOB_END"):
                # A dependency wait or cart-held service, never CPU work.
                delay=0
            else:
                delay-= _irq_overlap(spans,a["tick"],r["tick"])
                if delay < 0:
                    raise TraceError("ISR spans exceed CPU instruction gap")
            cpu_sum+=delay
            if (a["kind"],r["kind"]) not in WAIT_TYPES:
                gap_sum+=delay
        code.append((r["kind"],r["arg"],r["detail"],delay))
    return code,cpu_sum,gap_sum

def _calibrate_stat(rows_group,begin,end,transform=lambda a:a):
    bins=defaultdict(list)
    for rows in rows_group:
        for a,b,d in intervals(rows,begin,end):
            bins[transform(a)].append(d)
    return {k:_stat(v) for k,v in bins.items()}

def _classify(seq):
    """Assign exclusive stage, cache and unattributed CPU efforts.

    Span wall includes RSP and PI waits and cannot be called stage CPU work.
    This routine counts only calibrated work gaps, outside waits/SD service.
    """
    categories=[]
    stage_stack=[]
    cache_active=False
    per_stage=defaultdict(list)
    for kind,arg,detail,delay in seq:
        category=("cache_cpu" if cache_active else
                  "stage_cpu" if stage_stack else
                  "cpu_unattributed_gaps")
        categories.append(category)
        if stage_stack and category=="stage_cpu":
            stage_stack[-1][1]+=delay
        if kind=="STAGE_BEG":
            stage_stack.append([arg,0])
        elif kind=="STAGE_END":
            if not stage_stack or stage_stack[-1][0]!=arg:
                raise TraceError(f"unbalanced stage stack at {kind}:{arg}")
            stage_kind,stage_effort=stage_stack.pop()
            per_stage[stage_kind].append(stage_effort)
        elif kind=="CACHE_BEG":
            if cache_active:
                raise TraceError("nested cache op")
            cache_active=True
        elif kind=="CACHE_END":
            if not cache_active:
                raise TraceError("cache end without begin")
            cache_active=False
    if stage_stack or cache_active:
        raise TraceError("incomplete CPU stage or cache boundary")
    return categories,per_stage


def calibrate(case, session_index=None, capture_root=CAP_ROOT, sessions=SESSIONS):
    paths, all_rows=permitted_rows(case, capture_root, sessions)
    if session_index is not None:
        if session_index not in range(len(sessions)):
            raise ValueError("session index outside permitted calibration captures")
        paths,all_rows=[paths[session_index]],[all_rows[session_index]]
    skeletons=[_main_sequence(rows) for rows in all_rows]
    seqs=[x[0] for x in skeletons]
    keys=[[(kind,arg,detail) for kind,arg,detail,_ in seq] for seq in seqs]
    if not all(key==keys[0] for key in keys):
        raise TraceError("calibration sessions disagree in CPU program order")
    program=[
        Instruction(kind,arg,round(median(seq[i][3] for seq in seqs)),detail,i)
        for i,(kind,arg,detail) in enumerate(keys[0])
    ]
    stage_cpu_bins=defaultdict(list)
    for seq in seqs:
        _, per_stage=_classify(seq)
        for kind,values in per_stage.items():
            stage_cpu_bins[kind].extend(values)
    classification,_=_classify([(x.kind,x.arg,x.detail,x.delay) for x in program])
    for ins,category in zip(program,classification):
        object.__setattr__(ins,"category",category)
    stage_cpu_stats={kind:_stat(vals) for kind,vals in stage_cpu_bins.items()}
    rsp_by_id=defaultdict(list)
    rsp_by_kind=defaultdict(list)
    # The normal encoding: kind is arg >> 12. Correlate with RSP_WAIT.
    upper_bounds=defaultdict(list)
    for rows in all_rows:
        submit={}
        wait_beg={}
        for row in rows:
            if row["kind"]=="RSP_SUBMIT":submit[row["arg"]]=row["tick"]
            elif row["kind"]=="RSP_WAIT_BEG":wait_beg[row["arg"]]=row["tick"]
            elif row["kind"]=="RSP_WAIT_END":
                arg=row["arg"]
                if arg in submit and arg in wait_beg:
                    submit_to_end=row["tick"]-submit.pop(arg)
                    duration=row["tick"]-wait_beg.pop(arg)
                    rsp_by_kind[arg>>12].append((duration,arg))
                    if duration>THRESHOLD:
                        rsp_by_id[arg].append(submit_to_end)
                    else:
                        upper_bounds[arg].append(submit_to_end)
    # A command identity includes its full arg, distinguishing geometry within
    # one command kind; aggregate per-kind median is also reported.
    kind_stats={}
    for kind,dat in rsp_by_kind.items():
        waited=[dt for dt,_ in dat if dt>THRESHOLD]
        candidates=waited or [dt for dt,_ in dat]
        kind_stats[str(kind)] = {**_stat(candidates),
             "wait_threshold_ticks":THRESHOLD,"waited_samples":len(waited),
             "total_samples":len(dat),
             "upper_bound_only":not bool(waited)}
    rsp_ticks={}
    for id,durations in rsp_by_id.items():
        # Actual start <= SUBMIT; end >= WAIT_END in measurement view. For
        # long waits use submit->wait_end as duration (upper bound including
        # command setup), measured across calibration samples only.
        rsp_ticks[id]=round(median(durations))
    for id,durations in upper_bounds.items():
        if id not in rsp_ticks:
            rsp_ticks[id]=round(median(durations))
    pis=defaultdict(list)
    for rows in all_rows:
        for a,b,dur in intervals(rows,"PI_ISSUE","PI_COMPLETE"):
            pis[a["arg"]%10].append(dur)
    pi_stats={k:_stat(v) for k,v in sorted(pis.items())}
    pi_ticks={k:v["median_ticks"] for k,v in pi_stats.items()}
    sds=[d for rows in all_rows for _,_,d in intervals(rows,"SD_JOB_BEG","SD_JOB_END")]
    isr=[(b-a,weight) for rows in all_rows for a,b,weight in _isr_spans(rows)]
    isr_pi=[dur for dur,is_pi in isr if is_pi]
    # There is an idle-control ISR during SD reads, not PI completion: exclude
    # it when predicting the PI completion-preemption cost.
    fs=[d for rows in all_rows for _,_,d in intervals(rows,"FENCE_BEG","FENCE_END") if d<2000]
    cache=_calibrate_stat(all_rows,"CACHE_BEG","CACHE_END",lambda r:r["arg"])
    stage=_calibrate_stat(all_rows,"STAGE_BEG","STAGE_END",lambda r:r["arg"])
    starts=[[r["tick"] for r in rows if r["kind"]=="TOKEN_BEG"] for rows in all_rows]
    return Calibration(case,program,rsp_ticks,kind_stats,pi_ticks,pi_stats,
        round(median(sds)) if sds else 0, _stat(sds),
        round(median(isr_pi)) if isr_pi else 0,_stat(isr_pi),
        round(median(fs)),sum(x.delay for x in program),
        round(median(x[2] for x in skeletons)),cache,stage,
        [round((s[3]-s[1])/2) for s in starts],list(map(str,paths)),
        cpu_stage_work_ticks=sum(x.delay for x in program if x.category=="stage_cpu"),
        cpu_cache_work_ticks=sum(x.delay for x in program if x.category=="cache_cpu"),
        unattributed_cpu_gap_ticks=sum(x.delay for x in program if x.category=="cpu_unattributed_gaps"),
        stage_cpu_stats=stage_cpu_stats,
        rsp_upper_bound_ids=sorted(set(upper_bounds)-set(rsp_by_id)),
        initial_pi_residual_ticks=round(median(
            next(r["tick"] for r in rows if r["kind"]=="PI_COMPLETE" and r["arg"]==1242)
            -next(r["tick"] for r in rows if r["kind"]=="TOKEN_BEG")
            for rows in all_rows)) if case=="p5_steady" else 0)
