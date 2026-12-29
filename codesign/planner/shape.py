"""The bytes of one token, from the packed model's own manifest and the experts the decoder really chose. Nothing here is typed by hand
except the order in which the decoder asks for matrices (n1.h: n1_dense, n1_core, n1_engram, n1_head)."""
import json, os, sys
from collections import namedtuple
HERE = os.path.dirname(os.path.abspath(__file__))
if not __package__:  # The stand-alone planner scripts import shape directly.
    sys.path.insert(0, os.environ.get("T64_REPO", os.path.join(HERE, "..", "..")))
from codesign.event_sim.pi_cuts import pi_cuts

LAYERS = "ABCDE"; PASSES = 3; SITES = 15; TOPK = 32
Obj = namedtuple("Obj", "name kind bytes pieces")         # pieces: (cart address, bytes), contiguous neighbours joined

def join(ps):
    out = []
    for a, n in ps:
        if out and out[-1][0] + out[-1][1] == a: out[-1] = (out[-1][0], out[-1][1] + n)
        else: out.append((a, n))
    return tuple(out)

class Shape:
    def __init__(s, path=f"{HERE}/data/manifest-cart.json"):
        with open(path) as stream:
            s.manifest = json.load(stream)
        s.cart = s.manifest["cart"]; g = {}
        for k, (a, n) in s.cart.items():
            p, _, t = k.rpartition("."); g.setdefault(p if t.isdigit() else k, []).append((a, n))
        s.groups = g; s.obj = {}
        def add(name, kind, *parts):
            ps = [x for p in parts for x in g[p]]; s.obj[name] = Obj(name, kind, sum(n for _, n in ps), join(ps))
        for d in ("stem0", "stem1", "coda"):
            add(f"{d}.QKV", "dense", f"{d}.Q", f"{d}.K", f"{d}.V")
            for m in "OGUD": add(f"{d}.{m}", "dense", f"{d}.{m}")
        add("ngram", "dense", "ngram.kv")
        h = g["head"]; assert len(h) == 16
        s.obj["head.0"] = Obj("head.0", "dense", sum(n for _, n in h[:10]), join(h[:10])); s.obj["head.1"] = Obj("head.1", "dense", sum(n for _, n in h[10:]), join(h[10:]))
        for l in LAYERS:
            for p in (2, 3): add(f"{l}{p}.adapter", "adapter", f"{l}{p}.adapter")
            for m in ("route", "qkv", "o", "shared"): add(f"{l}.{m}", "resident", f"{l}.{m}")
        add("refine", "resident", "refine")
        ex = expert_addresses()
        for i, l in enumerate(LAYERS):
            for e in range(256): s.obj[f"{l}.x{e}"] = Obj(f"{l}.x{e}", "expert", ex["bytes"], ((ex["at"][i][e], ex["bytes"]),))
        covered = sorted(p for o in s.obj.values() for p in o.pieces)
        assert all(a + n <= b for (a, n), (b, _) in zip(covered, covered[1:])), "two objects share card bytes"
        s.in_card = sum(n for _, n in s.cart.values())
        s.named = sum(n for _, n in covered)

    def dense_order(s): return ["stem0.QKV", "stem0.O", "stem0.G", "stem0.U", "stem0.D", "ngram", "stem1.QKV", "stem1.O", "stem1.G", "stem1.U", "stem1.D",
                                "coda.QKV", "coda.O", "coda.G", "coda.U", "coda.D", "head.0", "head.1"]

    def steps(s, visits):
        """What each step of a token reads: [(step, [objects], resident objects)]. visits: 15 lists of 32 expert ids."""
        out = [(n, [n], []) for n in s.dense_order()[:11]]
        for v, ids in enumerate(visits):
            l = LAYERS[v % 5]; assert len(set(ids)) == TOPK
            out.append((f"visit{v}", ([f"{l}{v // 5 + 1}.adapter"] if v >= 5 else []) + [f"{l}.x{e}" for e in ids], [f"{l}.{m}" for m in ("route", "qkv", "o", "shared")] + ["refine"]))
        return out + [(n, [n], []) for n in s.dense_order()[11:]]

def expert_addresses():
    import re
    with open(f"{HERE}/data/expert_map.h") as stream:
        rows = re.findall(r"\{([\d u,]+)\}", stream.read())
    at = [[int(x) for x in re.findall(r"\d+", r)] for r in rows]; assert len(at) == 5 and all(len(r) == 256 for r in at)
    flat = sorted(x for r in at for x in r); return dict(at=at, bytes=min(b - a for a, b in zip(flat, flat[1:])))

def transfers(o, piece=True, page=131072):
    """The PI transfers that fetch one object: a cut at every page edge and, as built (piece=True), one transfer per matrix piece
    (33,024 bytes; 66,048 for the n-gram pair and the head). piece=False joins neighbours up to the page edge."""
    unit = None
    if piece and o.kind == "dense":
        unit = 66048 if o.name.startswith(("head", "ngra")) else 33024
    out = []
    for a, n in o.pieces:
        out.extend(pi_cuts(a, n, page, stride=unit, origin=o.pieces[0][0]))
    return out

def routes():
    with open(f"{HERE}/data/routes.json") as stream:
        return json.load(stream)
