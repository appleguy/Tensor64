"""Replay Broad64 with the event simulator, passing only in-memory inputs to X570.

Run from the repository with python -m codesign.event_sim.v6_resource_run
prefill DIRECTORY. DIRECTORY contains routes.tsv, attention and consumer.
The authored measurements remain at their original paths. No model or prompt
text is needed, only input IDs, router indices and calibrated clock records.
"""
from argparse import ArgumentParser
from base64 import b64encode
import gzip
import json
from pathlib import Path
import subprocess
import sys

from . import v6_prefill_schedule as prefill

# Stream the existing Python modules used by the entry point, including their
# package metadata. No staging, temporary checkout, bytecode or disk input files.
BOOT = r"""
import gzip, importlib.abc, importlib.util, json, sys
from pathlib import Path
n = int.from_bytes(sys.stdin.buffer.read(8), "little")
packet = json.loads(gzip.decompress(sys.stdin.buffer.read(n)))
sources = packet["modules"]
class Memory(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name in sources:
            return importlib.util.spec_from_loader(name, self, is_package=sources[name][0])
    def create_module(self, spec):
        return None
    def exec_module(self, mod):
        _, source, filename = sources[mod.__name__]
        if filename is not None:
            mod.__file__ = filename
        if source is not None:
            exec(compile(source, mod.__name__, "exec"), mod.__dict__)
sys.meta_path.insert(0, Memory())
reader = Path.read_text
def read_calibration(path, *args, **kw):
    if str(path) in packet["calibration"]:
        return packet["calibration"][str(path)]
    return reader(path, *args, **kw)
Path.read_text = read_calibration
from codesign.event_sim.v6_resource_run import execute
result = execute(packet["job"], packet["inputs"], sys.stdin.buffer)
Path.read_text = reader
with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", compresslevel=2, mtime=0) as stream:
    stream.write(json.dumps(result, separators=(",", ":"), allow_nan=False).encode())
"""


def read(path):
    return json.loads(path.read_bytes())


def inputs(directory, job, *, line_rates=False, paired=None, routes=None, lengths=None):
    cycle = directory.parents[2]
    base = cycle.parent
    studies = base.parent
    tape = studies/"broad64-20261227"/"v6.tsv"
    routes = routes or directory/"routes.tsv"
    payload = dict(physical=read(directory/"attention"/"score.json"),
                   costs=read(directory/"consumer"/"score.json")["costs"],
                   discovery=prefill.bindings(base), line_rates=line_rates)
    payload["costs"]["combine"] = read(
        cycle/"joint/placement/wide/combine/physical/score.json")["layouts"]["shift"]["cpu"]["median"]
    if paired is not None:
        payload["paired"] = read(paired)
    if job == "prefill":
        payload.update(
            tape=[s for s in tape.read_text().splitlines() if s.startswith("PROMPT\t")],
            trace=[s for s in routes.read_text().splitlines() if s.split("\t", 5)[4] == "0"],
            layout=read(studies/"v6-weight-c128-20261227/layout/layout.json")["mixes"]["V8"])
    else:
        from . import v6_resource_limits as decode
        payload.update(decode.bindings(base, directory, routes=routes, length_file=lengths))
    return payload


def execute(job, data, stream):
    if job=="token":
        from . import v6_token_search
        return v6_token_search.execute(data,stream)
    if job=="early":
        from . import v6_early_slates
        return v6_early_slates.execute(data,stream)
    reader = data.pop("reader","pc")
    if job == "prefill":
        result = prefill.broad64(**data, offline=True)
    else:
        from . import v6_resource_limits as decode
        with gzip.GzipFile(fileobj=stream, mode="rb") as prices:
            result = decode.replay(json.load(prices), **data)
    result["reader"] = reader
    return result


def remote(job, data, extra):
    modules = {}
    for name, mod in list(sys.modules.items()):
        if name != "codesign" and not name.startswith("codesign."):
            continue
        filename = getattr(mod, "__file__", None)
        modules[name] = (hasattr(mod, "__path__"), Path(filename).read_text() if filename else None, filename)
    modules["codesign.event_sim.v6_resource_run"] = (False, Path(__file__).read_text(), __file__)
    if job=="early":
        early=Path(__file__).with_name("v6_early_slates.py")
        modules["codesign.event_sim.v6_early_slates"]=(False,early.read_text(),str(early))
    cal = Path(sys.modules["codesign.tick_e2e.sp_dma_count_spin"].__file__).with_name(
        "sp_dma_count_spin_calibration.json")
    payload = gzip.compress(json.dumps(dict(modules=modules, job=job, inputs=data,
                                             calibration={str(cal):cal.read_text()})).encode(), 2)
    code = b64encode(BOOT.encode()).decode()
    entry = f'python3 -B -c "import base64;exec(base64.b64decode(\'{code}\'))"'
    return subprocess.run(["fleet-ssh", "x570", entry], check=True,
                          input=len(payload).to_bytes(8, "little")+payload+extra, stdout=subprocess.PIPE).stdout


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("prefill", "decode"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expert", type=Path)
    parser.add_argument("--routes", type=Path, help="Free STEP routes for all 64 original prompt IDs")
    parser.add_argument("--lengths", type=Path, help="Corresponding generated lengths and stop reasons")
    parser.add_argument("--reader", choices=("pc","native","packet","body","value","a12"), default="pc")
    parser.add_argument("--release", choices=("logical","d-complete","taper888"), default="logical")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--active", type=Path, help="Paired V6B single and dual bank packet measurements")
    parser.add_argument("--body", type=Path, help="Use V6D expanded Q/K/O with ordered V")
    parser.add_argument("--scale", choices=("w","s"), default="s")
    parser.add_argument("--value", type=Path, help="Matched V6V, V6R or V6A work and PI samples")
    parser.add_argument("--impl", choices=("c","t","rsp","a12"), default="t")
    parser.add_argument("--v-pair",type=Path,help="V6U, V6VT or V6XP prompt FP32 clocks")
    parser.add_argument("--v-pair-impl",choices=("m","s","native","stripe32","scheduled"),default="m")
    parser.add_argument("--v-copy-rate",type=float,default=100,help="FP32 scatter MB/s, zero for direct append")
    parser.add_argument("--long-first", action="store_true", help="Issue the larger part of a cut band first")
    parser.add_argument("--qkv-aligned", action="store_true", help="Page-align each QKV train and move O4–11")
    parser.add_argument("--signed", type=Path, help="V6X signed down activation and setup and prefill work")
    parser.add_argument("--signed-bank", choices=("s","d"), default="d")
    parser.add_argument("--pair", type=Path, help="Matched PI-idle V6M dual Q4 prompt pairs")
    parser.add_argument("--pair-mode", choices=("serial","reuse"), default="reuse")
    parser.add_argument("--head", type=Path, help="V6H dual stream with shared tied embedding mapping")
    parser.add_argument("--router", type=Path, help="Measured regular cold FFN norm and actual top four")
    parser.add_argument("--router-arm", choices=("b","s","p"),default="p")
    parser.add_argument("--detail", type=Path, help="Native expert b01 trace bound to the selected ledger")
    parser.add_argument("--bank", choices=("s","d"), default="s")
    parser.add_argument("--last-only", action="store_true", help="Retain all final K/V but only last query")
    parser.add_argument("--advance", action="store_true", help="Refill after the last source PI join")
    parser.add_argument("--banks", type=Path, help="Verified PI-idle single minus dual SP result for prefill")
    parser.add_argument("--first-down", action="store_true", help="Carry the initial down read across gating")
    parser.add_argument("--batch", action="append", choices=("1","8","16","32","full"))
    parser.add_argument("--line-rates", action="store_true")
    from . import v6_position_price as position
    parser.add_argument("--kv-mode",choices=tuple(position.MODES),help="V6PA rotary and matched reader")
    args = parser.parse_args()
    if (args.job == "decode") != bool(args.expert):
        parser.error("decode requires --expert, prefill does not use it")
    directory = args.directory.resolve()
    if bool(args.routes)!=bool(args.lengths) or bool(args.routes)!=(args.reader!="pc"):
        parser.error("supply an alternative reader with both --routes and --lengths")
    if args.reader!="pc" and not args.output:
        parser.error("give alternative readers their own output")
    packet = inputs(directory, args.job, line_rates=args.line_rates, paired=args.paired,
                    routes=args.routes, lengths=args.lengths)
    packet["reader"]=args.reader
    if (args.value or args.long_first or args.qkv_aligned or args.reader in ("value","a12")) and not args.body:
        parser.error("ordered V or split issue needs a complete body plan")
    expected={"value":"rsp","a12":"a12"}.get(args.reader)
    if expected!=(args.impl if args.impl in ("rsp","a12") else None) or (expected and not args.value):
        parser.error("RSP V needs its own clock and activation routes")
    if args.body:
        from .v6_projection import calibration
        if args.reader not in ("body","value","a12") or not args.active:
            parser.error("V6D requires its matching free body routes and V6B ledger")
        packet["projection_clock"]=calibration(read(args.body),args.scale,
                     read(args.value) if args.value else None,args.impl if args.value else None,
                     long_first=args.long_first,qkv_aligned=args.qkv_aligned)
    if args.kv_mode:
        packet["projection_clock"]=position.install(packet.get("projection_clock"),directory,args.kv_mode)
    if args.v_pair:
        if not (args.body and args.reader=="body" and args.job=="prefill" and args.value):
            parser.error("paired V only applies to ordered FP32 V prefill")
        from .v6_projection import with_value_pair
        packet["projection_clock"]=with_value_pair(packet["projection_clock"],read(args.v_pair),
                                                  args.v_pair_impl,args.v_copy_rate)
    if args.router:
        if not args.body:
            parser.error("router calibration requires a packet projection clock")
        from .v6_projection import with_router
        packet["projection_clock"]=with_router(packet["projection_clock"],read(args.router),args.router_arm)
    if args.signed:
        if not args.active:
            parser.error("signed packets require the measured expert clock")
        packet["signed_panel"]=read(args.signed)
        if args.job=="prefill":
            packet["signed_bank"]=args.signed_bank
    if args.pair:
        if args.job!="prefill" or args.bank!="d":
            parser.error("choose PI-idle row pairing for a dual-bank prompt")
        packet.update(pair_panel=read(args.pair),pair_mode=args.pair_mode)
    if args.job=="decode":
        packet["release"]=args.release
    if (args.banks or args.first_down or args.batch or args.last_only or args.advance) and args.job!="prefill":
        parser.error("for decode, choose a separately repriced expert ledger")
    if args.head:
        packet["head_panel"]=read(args.head)
    if args.active:
        if not args.paired or args.banks:
            parser.error("use --paired and --active without --banks")
        packet["stream_panel"]=read(args.active)
        if args.job=="prefill":
            packet["bank"]=args.bank
    if args.detail:
        if args.job!="decode":
            parser.error("the expert trace applies to decode")
        packet["detail"]=read(args.detail)
    if args.last_only:
        packet["last_only"]=True
    if args.advance:
        packet["advance"]=True
    if args.banks:
        from .v6_stream_price import PINS
        panel = read(args.banks)
        if (not args.paired or panel.get("rom_zhash")!=PINS["v6-consumer-stream"]
                or panel.get("evidence")!="MEASURED-PHYS"):
            parser.error("the dual bank sensitivity needs matched V6P and V6S scores")
        packet["bank_savings"]=panel["bank_savings"]
    if args.first_down:
        packet["first_down"]=True
    if args.batch:
        packet["batches"]=[v if v=="full" else int(v) for v in args.batch]
    result = remote(args.job, packet, args.expert.read_bytes() if args.expert else b"")
    score = json.loads(gzip.decompress(result))
    if not score.get("summary"):
        raise ValueError("empty replay")
    target = args.output or directory/args.job/"prices.json.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(result)
    print(target, len(result), score.get("metrics", {}).get("positions"))


if __name__ == "__main__":
    main()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
