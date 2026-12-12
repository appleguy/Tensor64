"""Dependency simulation of the actual R1 three-pass schedule. No console claims.

A retention slot holds the first-ranked dropless expert at one letter, within a
single token. A hit on later visits reuses exactly its packed bytes regardless
of which mixture slot picked it. No route prediction or history tying.
"""
from dataclasses import dataclass
from functools import partial
from trainer_core.l1.architecture import (
    EXPERT_FFN, EXPERTS, LETTERS, R1Architecture, STEMS,
)
from . import l1_tick as T


TILE = 1032
# Repack the still-pinned subset first inside the old stem envelope. All paths
# execute every projection. Removed pins are billed every token from cartridge.
DISPLACE = {
    0: ((), 0),
    1: (("q", "k", "v", "o"), 384),
    2: (("gate", "up", "q", "k"), 768),
    3: (("gate", "up", "down", "q", "k", "o"), 1184),
}


@dataclass(frozen=True)
class Policy:
    letters: str = ""
    spare: str = ""
    hits: tuple = ()
    lookup: int = 144

    def __post_init__(self):
        if len(self.letters) > 3 or len(self.spare) > 1 or len(set(self.letters+self.spare)) != len(self.letters+self.spare):
            raise ValueError("up to three distinct letters plus one spare")
        if not set(self.letters+self.spare) <= set("ABCDE") or self.lookup < 0:
            raise ValueError("unknown core letter or price")
        seen = set()
        for tag in self.hits:
            if (tag not in {f"p{p}.{l}.e{i}" for p in (1, 2)
                            for l in self.letters+self.spare for i in (0, 1)}
                    or tag[:4] in seen):
                raise ValueError("each retained ID can hit once per later visit")
            seen.add(tag[:4])

    @classmethod
    def replay(cls, routes, letters="", spare="", lookup=144):
        """One token [3, 5, 2] from an actual route trace. Count only exact IDs."""
        hits = []
        for l in letters+spare:
            j = ord(l)-65
            keep = int(routes[0][j][0])
            if not 0 <= keep < 29:
                raise ValueError("invalid top expert")
            for p in (1, 2):
                choices = list(map(int, routes[p][j]))
                if len(set(choices)) != 2 or min(choices)<0 or max(choices)>=29:
                    raise ValueError("invalid second visit")
                if keep in choices:
                    hits.append(f"p{p}.{l}.e{choices.index(keep)}")
        return cls(letters, spare, tuple(hits), lookup)


class R1(T.Decode):
    def __init__(self, c, refinement=128, policy=Policy()):
        if (c.shape != "deep512" or c.adapters != "both" or c.early_route or
                not c.paired or not c.interleave or c.cold or refinement not in (64,128)):
            raise ValueError("requires warm post-attention R1 with paired GQA, both adapters, F64/128")
        if policy.spare and c.panel_tiles != 72:
            raise ValueError("the 56-tile tail requires the 72-tile profile")
        self.program = R1Architecture(refinement)
        if T.SHAPES[c.shape] != (STEMS, len(LETTERS), EXPERTS, EXPERT_FFN):
            raise ValueError("Tick shape does not describe the requested R1 program")
        # Account for the shared refiner and post gains before deciding whether
        # coda Q/O must stream. A tiny panel can otherwise falsely avoid spill.
        super().__init__(c, reserve=3*refinement//4*TILE + 3*2048)
        self.policy, self.refinement = policy, refinement
        a, spans = self.mem, self.mem["spans"]
        # r1-panel-v1 emits the exponent directory, W8 routers, FP32 norms
        # and aligned scalar tables. Count the actual padded payload here.
        # Post-gains are accounted separately below. There is sufficient
        # space before the next 2 KiB bank boundary for both refinements.
        lo, hi = spans["router_norms_taps"]
        aligned_size = 158224
        if lo + aligned_size > spans["bank0"][0]:
            raise ValueError("router metadata no longer fits")
        spans["router_norms_taps"] = (lo, lo + aligned_size)
        for field in ("model_rom", "cold_payload"):
            a[field] += aligned_size - (hi - lo)
        end = a["rdram_high"]
        for name,size in (("refine", 3*refinement//4*TILE), ("post_gain", 3*2048)):
            spans[name] = (end,end+size)
            a["cold_payload"] += size
            a["model_rom"] += size
            end += size
        self.displaced, self.extra = DISPLACE[len(policy.letters)]
        s,b = spans["stems"]
        assert b-s == 1248*TILE
        a["cold_payload"] -= self.extra*TILE
        if self.extra:
            spans["stems"] = (s,b-self.extra*TILE)
            for i,l in enumerate(policy.letters):
                off = b-self.extra*TILE+i*384*TILE
                spans["keep_"+l] = (off,off+384*TILE)
        if policy.spare:
            spans["tail_"+policy.spare] = (end,end+56*TILE)
            end += 56*TILE
        a.update(rdram_high=end, rdram_margin=7597480-end, rom_margin=2**26-a["model_rom"])
        a["program_reserve"] = 2**21
        a["after_program"] = a["rom_margin"] - a["program_reserve"]
        if min(a["rdram_margin"],a["rom_margin"]) < 0:
            raise ValueError("R1 exceeds capacity")
        last = 0
        for lo,hi in sorted(spans.values()):
            assert last <= lo < hi
            last = hi
        self.kept = {}
        self.offsets = {}

    def matrix(self, name, g, rows, dep, streamed=False, route=None):
        if name.startswith("stem0.") and name.split(".")[1] in self.displaced:
            streamed = True
        return super().matrix(name, g, rows, dep, streamed, route)

    def fetch(self, name, size, route):
        words = name.split(".")
        if len(words) != 5 or words[2] not in ("e0","e1"):
            return super().fetch(name, size, route)
        p,l,slot,matrix,part = words
        whole = l in self.policy.letters
        tail = l == self.policy.spare and matrix == "gate" and part == "1"
        fill = p == "p0" and slot == "e0"
        hit = ".".join(words[:3]) in self.policy.hits
        if not ((whole or tail) and (fill or hit)):
            return super().fetch(name, size, route)
        key = (l,matrix,part)
        block = ("keep_" if whole else "tail_")+l
        lo,hi = self.mem["spans"][block]
        if fill:
            source = super().fetch(name, size, route)
            begin = self.offsets.get(l,lo)
            assert begin+size <= hi and key not in self.kept
            self.offsets[l] = begin+size
            self.labels[source].update(bank=block,addr=begin)
            self.kept[key] = source
            return source
        source = self.kept[key]
        assert size == self.labels[source]["bytes"]
        self.counts["retained_bytes"] += size
        # Preserve double-buffer issue credits conservatively. No copy, PI transfer
        # or extra SP DMA. Only use the pointer after this visit's actual router.
        return self.add(name+".reuse",0,(),[source,route],"retained",
                        bank=block,addr=self.labels[source]["addr"],bytes=size,route=route)

    def route(self, tag, x, experts):
        dep = super().route(tag,x,experts)
        if tag[-1] in self.policy.letters+self.policy.spare:
            dep = self.cpu(tag+".lookup",self.policy.lookup,[dep],"cache_lookup")
        return dep

    def visit_plan(self, stems, letters):
        for op in self.program.visits:
            yield op.tag, op.pass_index, op.inject_engram, op.adapter is not None

    def attention(self, tag, x, norm, slot, *args):
        op = self.program.visits[slot]
        if (tag, slot) != (op.tag, op.history):
            raise ValueError("R1 visit or cache slot mismatch")
        res,route = super().attention(tag,x,norm,slot,*args)
        if op.reads == 1:
            return res,route
        # E reread refines the residual BEFORE routing, with new Q and O only.
        z = self.vector(tag+".before","norm_quant",512,res)
        sub = tag+".read"
        q = self.matrix(sub+".q",8,16,z)
        q = self.cpu(sub+".rotate",512*25,[q],"q_rotate")
        self.page(sub+".kv","attention",q)
        keys = [self.command(f"{sub}.kdot{2*h}","attention",q,9472,18,16384*.475*.75,
                             kv_head=h,queries=2,slot=slot) for h in range(4)]
        p = T.price("softmax_weight")["cases"]["smooth_worst" if self.c.smooth else "peaky_random"]
        values = []
        for h,key in enumerate(keys):
            name = f"{sub}.att{2*h}"
            soft = self.cpu(name+".soft",2*(p["intercept_ticks"]+self.c.positions*p["ticks_per_key"]+128*12),
                            [key],"softmax_bridge")
            values.append(self.command(name+".vdot","attention",soft,9216,10,16384*.719*.75,
                                       kv_head=h,queries=2,slot=slot))
        v = self.cpu(sub+".merge",512*18,values,"value_bridge")
        o = self.matrix(sub+".o",8,16,self.vector(sub+".oq","activation_quant",512,v))
        return self.vector(sub+".res1","residual_add",512,res,o), route

    def refine(self, tag, z):
        f = self.refinement
        a = self.ffn(tag,z,f,False)
        o = self.matrix(tag+".down",f//64,16,a)
        x = self.vector(tag+".sum","residual_add",512,z,o)
        return self.vector(tag+".renorm","norm_quant",512,x)

    def experts(self, tag, norm, route, width, adapted):
        z = self.refine(tag+".micro0",norm)
        acts = []
        for i in (0,1):
            e = tag+f".e{i}"
            gate = self.matrix(e+".gate",8,16,z,True,route)
            if i == 0:
                zz = self.refine(tag+".micro1",z)
            up = self.matrix(e+".up",8,16,zz,True,route)
            prod = self.vector(e+".product","swiglu",512,gate,up)
            acts.append(self.vector(e+".aq","activation_quant",512,prod))
        out = [self.matrix(tag+f".e{i}.down",8,16,a,True,route) for i,a in enumerate(acts)]
        return self.cpu(tag+".mix",512*(32 if adapted else 24),[*out,adapted,route],"mixture")

    def build(self):
        super().build()
        # Issue the first non-cached expert request before any ready microsteps.
        targets = {}
        for task in self.tasks:
            if task.name.endswith(".pi_issue") and task.name.startswith("p"):
                targets.setdefault(task.name[:4],task)
        if set(targets) != {op.tag for op in self.program.core}:
            raise ValueError("R1 issued a different set of expert sites")
        skip = {v.name for v in targets.values()}
        ordered = []
        for t in self.tasks:
            if t.name.endswith(".micro0.gate.0.submit"):
                ordered.append(targets[t.name[:4]])
            if t.name not in skip:
                ordered.append(t)
        self.tasks = ordered
        assert self.counts["weight_pi"] == (13312+self.extra)*TILE-self.counts["retained_bytes"]
        if self.counts["projection_mac"] != self.program.projection_mac:
            raise ValueError("scheduled projections differ from the architecture")
        for l,addr in self.offsets.items():
            z = "keep_" if l in self.policy.letters else "tail_"
            assert self.mem["spans"][z+l][1] == addr
        return self


def simulate(config=None, *, refinement=128, policy=Policy()):
    if config is None:
        config = T.Config(shape="deep512",adapters="both")
    return T.simulate(config, decoder=partial(R1,refinement=refinement,policy=policy))


def simulate_document(document, config=None, *, policy=Policy(), identity=None):
    """Reject stale graph or checkpoint pairings before scheduling hardware work."""
    program = R1Architecture.from_document(document)
    if identity is not None:
        program.check_identity(identity)
    return simulate(config, refinement=program.refinement, policy=policy)


def simulate_onnx(root, *, checkpoint_sha256, config=None, policy=Policy()):
    """Price a verified R1 export with Tick's device costs, never host ORT timing."""
    from trainer_core.l1.onnx_contract import read_bundle

    program = read_bundle(root, checkpoint_sha256=checkpoint_sha256)
    result, schedule, graph = simulate_document(program.document(), config, policy=policy)
    result["onnx_source"] = dict(architecture_sha256=program.digest,
                                 checkpoint_sha256=checkpoint_sha256)
    return result, schedule, graph
