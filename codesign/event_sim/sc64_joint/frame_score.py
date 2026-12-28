"""Compare the release and shorter recorder on one unbroken A12 frame."""
import json

from .activation_score import observe
from .frame import arguments, files, programs, render
from .ledger import check
from .ledger_score import ERRORS, reduce_layer
from .replay_score import records
from .run import read_log
from .staged_score import boundary
from .state_trace import activity
from .window_trace_score import PAD

OPEN = ("index","quiet","previous")
STOP = ("index","end","jobs")
CLOSE = ("mode","status","first","end","commands","stops","count")
WORD = ("index","kind","ticks","value")


def layer_bus(text, window, previous, *, handoff=None, marked=False):
    layer = window.layer
    # An unrecorded signed handoff keeps the inherited absolute cursor in
    # the ledger. The card model counts only new multi-block commands.
    cursor = layer.cursor if handoff is None else layer.cursor-handoff
    begin, = records(text,"FOPEN",OPEN)
    stop, = records(text,"FEND",STOP)
    check((begin["index"], begin["quiet"], begin["previous"]) ==
          (layer.number,window.quiet,cursor) and stop["index"] == layer.number and
          stop["jobs"] == cursor+len(layer.descriptors), "changed frame cursor or clock")
    data = reduce_layer(layer,"off",text)
    control, end = data["start"], data["end"]
    marker = control["origin"]-previous-window.quiet
    # The PI master holds a marker for 112 * 16.0013 + 20 ns. Its
    # asynchronous phase can add a clock at either observation.
    trailing = stop["end"]-control["origin"]-end["end"]
    permitted = (181,182) if handoff is None or marked else (0,)
    check(marker in permitted and trailing in permitted and
          end["end"]==end["joined"] and end["jobs"]==end["stops"] and not end["joins"],
          "unexpected traffic between layers")
    events = records(text,"FPIN",("tick","before","value"))
    last = tick = 0
    for event in events:
        check(tick<event["tick"]<=end["end"] and event["before"]==last!=event["value"]
              and event["value"]<8,"noncontiguous SD monitor")
        tick, last = event["tick"],event["value"]
        event["at"] = tick + control["origin"]
    check(last==0 and events, "last active SD state")
    seams = boundary(data,layer,"stage611")
    probes = observe(data,layer,window.native,window.origin,window.gates)
    check(all(x["seen"]==x["predicted"] for x in probes if x["checked"]),
          "gate HEAD diverged from plan")
    data.update(pins=events,open=begin,close=stop,marker_clocks=marker,
                seams=seams,trailing_clocks=trailing,checks=[x for x in probes if x["checked"]])
    return data


def decode(text, mode, windows, after):
    check(text.splitlines().count("FRAME_OK")==1 and "FAIL" not in text and
          "%Error" not in text and "MODEL fifo overflow" not in text, "failed frame")
    close, = records(text,"FCLOSE",CLOSE)
    words = records(text,"TRWORD",WORD)
    _, *sections = text.split("FOPEN,")
    now = close["first"]
    layers = []
    for window, section in zip(windows, sections, strict=True):
        data = layer_bus("FOPEN,"+section, window, now)
        now = data["close"]["end"]
        layers.append(data)
    check(close["end"]-now-after in (181,182) and
          close["commands"]==2*close["stops"]==2*layers[-1]["close"]["jobs"],
          "missing tail activity or wrong command count")
    return layers, close, words


def status(name, close, words):
    limit = 2048 if name=="ordinary" else 2560
    start = 1024 if name=="extended" else 2048
    n = len(words)
    full = n==limit
    expected = start+2*n + (0 if name=="off" else 0x8000) + (0x2000 if full else 0)
    check(close["count"]==n<=limit and close["status"]==expected and
          close["mode"]==dict(off=0, release=11, ordinary=11, extended=75)[name] and
          (name=="off")== (not words),"unexpected frame origin, full, lost or count")
    for i,w in enumerate(words):
        check(i==w["index"] and w["kind"] in (0,4,5) and 0<=w["ticks"]<8192
              and (w["kind"]!=0 or w["value"]==0 and w["ticks"]>=PAD)
              and (w["kind"]!=5 or 0<=w["value"]<8),"bad frame record")
    return dict(capacity=limit,origin=start*2,full=int(full),status=close["status"],
                remaining=limit-n,**activity(words))


def timeline(bus, words):
    """Relate actual pin states to stored transitions in the complete capture."""
    events = [e for layer in bus for e in layer["pins"]]
    markers = [0]+list(range(0x6201,0x6201+2*len(bus)))+[0x62ff]
    check([w["value"] for w in words if w["kind"]==4]==markers,
          "missing frame marker")
    cumulative = index = 0
    states, locations, residuals = [], [], []
    for w in words:
        cumulative += w["ticks"]
        if w["kind"]==5:
            states.append(w["value"])
            check(index<len(events) and events[index]["value"]==w["value"], "missed SD edge")
            residuals.append(events[index]["at"]-32*cumulative)
            index+=1
        elif w["kind"]==4:
            locations.append(dict(marker=w["value"],count=w["index"]+1,
                                  states=index,elapsed=cumulative))
    check(len(states)==len(events) and states,"state count mismatch")
    return locations, max(residuals)-min(residuals)


def score(args, arms):
    windows, after = programs(args.root.resolve(),args.policy)
    expected = render(windows, after)
    frames = {}
    reference = None
    for name, build, mode in arms:
        source, log = files(build,args.policy,mode)
        check(source.read_text()==expected,"frame source mismatch")
        bus,close,words = decode(read_log(log,"FRAME_OK"),mode,windows,after)
        if reference is None:
            reference = bus, {k:v for k,v in close.items() if k not in ("mode","status","count")}
        check(bus==reference[0] and all(close[k]==v for k,v in reference[1].items()),
              "recorder traffic changed the bus")
        frames[name] = dict(close=close,words=words,counts=status(name,close,words))
    bus, intervals = reference
    release = frames["release"]["words"]
    ordinary = frames["ordinary"]["words"]
    check(release == frames["extended"]["words"] and
          release[:min(2048,len(release))] == ordinary and len(release)<2560,
          "short readback differs from release")
    markers, error_span = timeline(bus,release)
    layers = []
    for i,b in enumerate(bus):
        ends = b["end"]
        opening, closing = markers[1+2*i:3+2*i]
        checks = b["checks"]
        pins = b["pins"]
        layers.append(dict(index=i,open=opening["count"],close=closing["count"],
                           states=len(pins),combined=sum(e["before"]==3 and e["value"]==0 for e in pins),
                           quiet=b["open"]["quiet"],marker=b["marker_clocks"],
                           tail_to_join=ends["joined"]-b["posts"][0]["end"],
                           joins=ends["joins"],wrap=ends["wrap"],jobs=ends["jobs"],
                           pi=ends["requests"],checks=len(checks),hits=sum(x["carried"] for x in checks),
                           seams=len(b["seams"]),min_slack=min(
                               (s["signed_slack"] for s in b["seams"]),default=0)))
    metrics = dict(layers=len(layers),arms=len(arms),steps=len(frames),
                   joined=sum(r["tail_to_join"] for r in layers),
                   span=intervals["end"]-intervals["first"],tail=after,
                   seam_count=sum(r["seams"] for r in layers),
                   min_slack=min(r["min_slack"] for r in layers if r["seams"]),
                   gate_checks=sum(r["checks"] for r in layers),hits=sum(r["hits"] for r in layers),
                   combined=sum(r["combined"] for r in layers),align_span=error_span,
                   lost_records=len(release)-len(ordinary),
                   minimum=min(b["end"]["minimum"] for b in bus))
    metrics["marker_ticks"]=sum(b["marker_clocks"]+b["trailing_clocks"] for b in bus)
    metrics["quiet"]=sum(r["quiet"] for r in layers)
    metrics["terminal_ticks"]=intervals["end"]-bus[-1]["close"]["end"]-after
    check(metrics["span"]==sum(b["end"]["end"] for b in bus)+metrics["quiet"]+after+
          metrics["marker_ticks"]+metrics["terminal_ticks"], "incomplete frame accounting")
    for k in ("jobs","stops","cmds","wrap","posts","requests","polls","catchup","sd_bytes",
              "visits","words","refresh","active_pi",*ERRORS):
        metrics[k]=sum(b["end"][k] for b in bus)
    for name,frame in frames.items():
        metrics.update({f"{name}_{k}":v for k,v in frame["counts"].items()})
    check(metrics["release_dma"]==metrics["release_dat"]==metrics["jobs"],
          "missed an SD busy interval")
    return dict(bus=bus,arms=frames),dict(metrics=metrics,layers=layers,markers=markers)


def cli():
    args, arms=arguments(__doc__,reduce=True)
    raw,summary = score(args, arms)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,value in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value,f,separators=(",",":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
