#!/usr/bin/env python3
"""HOST/ANALYTIC, UNCLEAN: candidate-shaped byte DAG, never an N64 timer.

The numerical fixture is intentionally a bounded repeated-pattern canary machine,
NOT a transformer or the packed numerical ABI. Every logical byte participates in
the CRC (32-byte repeated patterns, including tail), while storage is compressed.
An immutable producer oracle and a finite, aliasable arena are replayed separately.
No model weights, text, accelerators, emulator or console are accessed.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import re
import struct
import zlib

HERE = Path(__file__).resolve().parent
STRICT = 7_597_480
RESIDUALS = [
    "shape fixture, no trained candidate or quality measurement",
    "repeated-pattern CRC operators do not implement transformer numerical ABI",
    "symbolic media addresses; exact N6 map not bound",
    "fixture INT4 packing and Q6 tiling require N1/export ABI agreement",
    "no candidate ELF, allocator/stack/framebuffer/tokenizer high-water proof",
    "all candidate durations UNPRICED; no hardware speed claim",
    "model-data residuals retained: legacy 178 train/4 validation hits unmapped; "
    "semantic/source-family/SFT overlap coverage incomplete; no clean-data claim",
]


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def packed(params):
    # Source's footprint convention, NOT a verified exporter ABI.
    return (params + 1) // 2 + 2 * ((params + 511) // 512)


def crc(pattern, n):
    """Exact CRC of n logical bytes; bounded materialization <=64 KiB."""
    assert len(pattern) == 32 and n >= 0
    slab = pattern * 2048
    acc = 0
    while n >= len(slab):
        acc = zlib.crc32(slab, acc)
        n -= len(slab)
    return zlib.crc32(slab[:n], acc) & 0xFFFFFFFF


def pattern(op, attrs, inputs):
    # Inputs are logical CRCs in declared read order. These are fixture operators.
    b = json.dumps([op, attrs, inputs], sort_keys=True, separators=(",", ":")).encode()
    return hashlib.blake2s(b).digest()


def target_token(token):
    # A bounded autoregressive fixture; not logits from a language model.
    return (int(token) * 17 + 31) % 16384


def evaluate(ev, input_patterns, buffers):
    """Fixture semantics, including real copy/view and independent batch lanes."""
    fingerprints = [crc(p,buffers[b]["bytes"]) for p,b in zip(input_patterns,ev["reads"])]
    if ev["kind"] == "pi.complete":
        # Reloading an expert must not silently change its logical bytes.
        asset = re.sub(r" loop[0-9]+$", "", ev["attrs"]["asset"])
        if asset.startswith("input row p"):
            asset = "input_embedding"
        elif asset.startswith("head B vocabulary block "):
            asset = "head_B"
        return [pattern("synthetic.immutable.asset", {"asset":asset,"offset":ev["attrs"]["offset"]}, [])]
    if ev["kind"] == "view.weight":
        offset = ev["attrs"].get("offset",0)
        assert offset+buffers[ev["writes"][0]]["bytes"] <= buffers[ev["reads"][0]]["bytes"]
        shift = offset % 32
        return [input_patterns[0][shift:]+input_patterns[0][:shift]]
    if ev["kind"] == "matrix.tiled":
        return [pattern("matrix.independent_lane", {"shape":ev["attrs"]["shape"],"position":p},
                        [fingerprints[0],fingerprints[i+1]])
                for i,p in enumerate(ev["attrs"]["positions"])]
    return [pattern(ev["kind"],ev["attrs"],fingerprints)] * len(ev["writes"])


def overlap(a, b):
    return a[0] < b[0] + b[1] and b[0] < a[0] + a[1]


class Graph:
    def __init__(self, m, context, mode, rejection):
        self.events = []
        self.buffers = {}
        self.last_resource = {}
        self.oracle = {}
        self.overlay_source = None
        self.m, self.context, self.mode, self.rejection = m, context, mode, rejection

    def event(self, name, kind, reads=(), outputs=(), deps=(), resources=("CPU",),
              attrs=None, traffic=None, template=None):
        idx = len(self.events)
        eid = f"e{idx:05d}"
        dependencies = set(deps)
        for bid in reads:
            dependencies.add(self.buffers[bid]["producer"])
        # A concrete conservative issue order per resource; no global serialization.
        for resource in resources:
            if resource in self.last_resource:
                dependencies.add(self.last_resource[resource])
            self.last_resource[resource] = eid
        ev = dict(id=eid, ordinal=idx, name=name, kind=kind, deps=sorted(dependencies),
                  reads=list(reads), writes=[], resources=list(resources),
                  owner="HOST fixture scheduler; future guest " + "/".join(resources),
                  duration={"status": "UNPRICED", "ticks": None,
                            "reason": "no transferable exact-candidate measurement"},
                  bytes=traffic or {}, attrs=attrs or {}, completion_fence=eid)
        if template:
            ev["microtrace"] = template
        for suffix, n, space, slot in outputs:
            bid = eid + "/" + suffix
            self.buffers[bid] = dict(id=bid, bytes=n, aligned_bytes=(n+15)//16*16,
                                     alignment=16, space=space, slot_class=slot,
                                     producer=eid, consumers=[],
                                     representation="32-byte repeated synthetic pattern")
            ev["writes"].append(bid)
        ps = evaluate(ev,[self.oracle[b] for b in reads],self.buffers)
        for bid,p in zip(ev["writes"],ps):
            self.oracle[bid] = p
            self.buffers[bid]["expected_crc32"] = f"{crc(p,self.buffers[bid]['bytes']):08x}"
        for bid in reads:
            self.buffers[bid]["consumers"].append(eid)
        self.events.append(ev)
        return (eid, *ev["writes"])

    def cpu(self, name, kind, reads=(), n=1024, attrs=None, deps=(), slot="auto"):
        return self.event(name, kind, reads, [("value", n, "RDRAM", slot)], deps,
                          attrs=attrs,
                          traffic={"rdram_read": sum(self.buffers[b]["bytes"] for b in reads),
                                   "rdram_write": n})[1]

    def source(self, name, n, slot="auto", attrs=None):
        return self.cpu(name, "fixture.source", n=n, slot=slot, attrs=attrs or {"seed": name})

    def pi(self, name, n, reads=(), slot="auto", offset=0):
        prepare = self.event(name+" cache prepare", "cache.prepare_pi_destination", reads,
                             attrs={"operation": "line-exclusive destination; writeback/invalidate before DMA",
                                    "line_bytes": 16, "range_bytes": (n+15)//16*16})[0]
        issue = self.event(name+" issue", "pi.issue", reads, deps=[prepare],
                           resources=("CPU", "PI"),
                           attrs={"source": "symbolic_asset:"+name, "offset": offset,
                                  "physical_binding": "MISSING_N6", "maximum_inflight": 1})[0]
        _, payload = self.event(name+" complete", "pi.complete", reads,
                                [("payload", n, "RDRAM", slot)], [issue], resources=("PI",),
                                attrs={"asset": name, "offset": offset},
                                traffic={"pi_cart_to_rdram": n, "rdram_write": n},
                                template={"type": "pi_segments", "length": n,
                                          "max_segment_bytes": 16384,
                                          "source_alignment_assumption": 16,
                                          "forbid_64KiB_crossing": True,
                                          "binding": "symbolic only; segment generator below",
                                          "per_segment_order": ["issue", "busy/full completion fence"]})
        self.buffers[payload]["write_start"] = prepare
        self.event(name+" visibility", "cache.pi_visibility", [payload],
                   attrs={"operation": "completion then invalidate cached CPU alias; sync before consume",
                          "uncached_consumer": "still requires PI completion"})
        return payload

    def overlay(self, kernel):
        # Conservatively charge every call; no undocumented overlay residency saving.
        if self.overlay_source is None:
            self.overlay_source = self.source("nonexecutable synthetic overlay image",4096,
                                               attrs={"instruction_bytes":"fixture canary, no RSP code"})
        return self.event("overlay "+kernel, "rsp.overlay_swap", [self.overlay_source], resources=("CPU", "SP", "RSP"),
                          traffic={"sp_rdram_to_imem": 4096, "rdram_read": 4096},
                          attrs={"kernel": kernel, "bytes": 4096,
                                 "status": "fixture full-IMEM envelope, no compiled overlay",
                                 "fences": ["previous RSP return", "SP DMA completion", "instruction visibility"]})[0]

    def matrix(self, name, weights, activations, outrows, incols, positions):
        assert outrows % 32 == 0 and incols % 64 == 0
        tiles = (outrows//32)*(incols//64)
        npos = len(positions)
        assert self.buffers[weights]["bytes"] == packed(outrows*incols)
        ov = self.overlay(name)
        # Synchronous reusable DMEM scratch, highest M=8 needs 3400 B.
        dmem = 1032 + 128*npos + 128*npos + 64+32*npos
        assert dmem <= 4096
        template = dict(type="q6_fixture_tiled_matrix", outrows=outrows, incols=incols,
                        positions=positions, tiles=tiles, packed_bytes_per_tile=1032,
                        metadata_bytes_per_output_group=64+32*npos,
                        dmem_peak_bytes=dmem,
                        dmem_regions={"weight_codes_scales": [0, 1032],
                                      "activation": [1032, 128*npos],
                                      "accumulator_output": [1032+128*npos, 128*npos],
                                      "metadata": [1032+256*npos, 64+32*npos]},
                        ordered_body=["metadata SP issue/complete per 32 output rows",
                                      "for each 64 input columns: weight SP issue/complete",
                                      "activation SP issue/complete; compute/accumulate all positions",
                                      "output SP issue; join output completion before scratch reuse"],
                        warning="fixture scale bytes and DMEM ABI, not production-Q6 implementation")
        metadata = self.cpu(name+" tile metadata", "matrix.metadata", n=64+32*npos,
                            attrs={"shape":[outrows,incols],"positions":positions,
                                   "policy":"same bounded metadata area rewritten for each output group"})
        reads = [weights] + list(activations) + [metadata]
        assert len(activations) == npos
        cache = self.event(name+" SP cache preparation", "cache.prepare_sp", reads,
                           deps=[ov], attrs={"operations":["write back CPU-produced SP input lines",
                                                          "writeback/invalidate exclusive output lines before SP writes"],
                                             "output_bytes":outrows*4*npos,
                                             "cache_line_bytes":16})[0]
        submit = self.event(name+" RSPQ submit/flush", "rspq.submit_flush", deps=[cache],
                            attrs={"queue":"synchronous fixture command body; exact command ABI missing"})[0]
        result = list(self.event(name, "matrix.tiled", reads,
                          [(f"accum_p{p}", outrows*4, "RDRAM", "auto") for p in positions], [ov],
                          resources=("CPU", "SP", "RSP"),
                          attrs={"shape": [outrows, incols], "positions": positions},
                          traffic={"sp_rdram_to_dmem": packed(outrows*incols)+128*npos*tiles+
                                   (64+32*npos)*(outrows//32),
                                   "sp_dmem_to_rdram": outrows*4*npos,
                                   "rdram_read": packed(outrows*incols)+128*npos*tiles+
                                   (64+32*npos)*(outrows//32),
                                   "rdram_write": outrows*4*npos,
                                   "macs": outrows*incols*npos}, template=template)[1:])
        self.event(name+" RSPQ wait / SP visibility", "rspq.wait_visibility", result,
                   attrs={"operations":["wait command return and every output DMA completion",
                                         "invalidate CPU cached output alias", "sync before CPU read"],
                          "submit_fence":submit})
        for bid in result:
            self.buffers[bid]["write_start"] = cache
        return result

    def finish(self):
        # Allocate full logical sizes, even though host payload storage is compressed.
        byid = {e["id"]: e for e in self.events}
        for b in self.buffers.values():
            b.setdefault("write_start", b["producer"])
            birth = byid[b["write_start"]]["ordinal"]
            b["birth"] = birth
            b["last_use"] = max([birth]+[byid[x]["ordinal"] for x in b["consumers"]])
            b["release_fences"] = b["consumers"] or [b["producer"]]
        fixed = {"core0": 875136, "core1": 875136, "expert": 495360, "head": 33024}
        base = 0
        fixed_ranges = {}
        for slot, n in fixed.items():
            fixed_ranges[slot] = (base, n)
            base += n
        arenas = []
        for b in self.buffers.values():
            if b["slot_class"] in fixed_ranges:
                address, cap = fixed_ranges[b["slot_class"]]
                assert b["aligned_bytes"] <= cap
            else:
                # Deterministic first-fit over already assigned intervals.
                address = base
                for _ in range(len(arenas)+1):
                    candidates = [a for a in arenas if a["last_use"] >= b["birth"]
                                  and overlap((address, b["aligned_bytes"]),
                                              (a["address"], a["aligned_bytes"]))]
                    if not candidates:
                        break
                    address = (max(a["address"]+a["aligned_bytes"] for a in candidates)+15)//16*16
                cap = b["aligned_bytes"]
            b["address"], b["capacity"] = address, cap
            # Every previous occupant's producer AND readers must precede this write.
            previous = [a for a in arenas if overlap((address, b["aligned_bytes"]),
                                                     (a["address"], a["aligned_bytes"]))]
            for a in previous:
                if a["last_use"] >= b["birth"]:
                    raise ValueError("LIVE_BUFFER_OVERWRITE: "+a["id"]+" -> "+b["id"])
                for fence in a["release_fences"]:
                    byid[b["write_start"]]["deps"].append(fence)
            byid[b["write_start"]]["deps"] = sorted(set(byid[b["write_start"]]["deps"]))
            arenas.append(b)
        peak = max((b["address"]+b["aligned_bytes"] for b in arenas), default=0)
        live_peak = max(sum(b["aligned_bytes"] for b in arenas if b["birth"] <= i <= b["last_use"])
                        for i in range(len(self.events)))
        return dict(schema="tensor64.n2.shadow-graph.v1", labels=["HOST", "ANALYTIC", "UNCLEAN"],
                    residuals=RESIDUALS, m=self.m, context=self.context,
                    route_mode=self.mode, rejection=self.rejection,
                    trace_kind="fixed-route-shadow" if self.mode == "fixed" else "causal-canary-shadow",
                    causal_model_trace=False,
                    events=self.events, buffers=list(self.buffers.values()),
                    fixture_arena_peak_bytes=peak, fixture_sum_live_peak_bytes=live_peak,
                    whole_candidate_memory_fit="INDETERMINATE; unresolved ELF/system terms",
                    fixed_regions=fixed_ranges,
                    timer={"counter": "future modular CP0 Count; no ticks acquired",
                           "start": "before transaction snapshot, draft and first request",
                           "end": "after commit, output render fence and all PI/SP/RSP drains",
                           "included": ["draft", "verify", "repair suffix", "cache maintenance", "render", "commit"],
                           "steady_boundary": "previous visible committed output fence -> current one",
                           "separate": ["boot", "prompt ingest/prefill", "first output", "whole prompt-to-visible run"],
                           "long_runs": "sum wrap-safe short deltas into uint64; calibrate before seconds"})


def submatrix(g, name, core, offset, rows, cols, xs, positions):
    # A logical view retains the parent core through every consumer, without extra allocation.
    view = g.cpu(name+" view", "view.weight", [core], n=packed(rows*cols),
                 attrs={"offset": offset, "length": packed(rows*cols), "parent": core})
    # View is a declared materialized fixture copy; count its cost, do not claim free aliasing.
    result = g.matrix(name, view, xs, rows, cols, positions)
    return result[0] if len(positions) == 1 else result


def build(m=1, context=256, mode="causal", rejection="all"):
    assert m in (1,2,4,8) and context in (128,256) and mode in ("fixed", "causal")
    g = Graph(m, context, mode, rejection)
    tokens = [73]
    reject_at = None if rejection == "all" else (0 if rejection == "zero" else max(0,(m-1)//2))
    for p in range(m-1):
        nxt = target_token(tokens[-1])
        if p == reject_at:
            nxt = (nxt+1) % 16384
        tokens.append(nxt)
    state = g.source("committed position / RoPE / 2-token history / previous early source", 1048,
                     attrs={"position": 256, "history_ids": [11,19], "source": "synthetic previous early state"})
    kv = [g.source(f"committed hot KV layer {l}", context*272,
                   attrs={"layer": l, "context": context, "row_bytes": 272,
                          "precision": "INT8 K/V 256 B + 16 B fixture scales"}) for l in range(10)]
    constants = g.source("resident routers step-embeddings norms Engram projections", 204800+20480+43008+264192,
                         attrs={"router": "FP32 10x10x512", "projection": "INT4 2x512x512",
                                "all_bytes": "fixture, excluded unknown executable/system baseline"})
    snapshot = g.cpu("transaction begin / rollback metadata", "transaction.begin", [state], n=1048)
    draft = g.cpu("bounded draft recurrence", "draft", [snapshot], n=4*m,
                  attrs={"input_ids": tokens, "proposals": m-1, "fixture_rejection": rejection,
                         "work": "M-1 integer recurrence evaluations; not a student drafter"})
    xs, engrows = [], []
    for p, tok in enumerate(tokens):
        row = g.pi(f"input row p{p}", 272, [draft], offset=272*tok)
        xs.append(g.cpu(f"input row decode p{p}", "input.decode", [row], attrs={"position": p, "token": tok}))
        req = g.cpu(f"Engram hash requests p{p}", "engram.hash", [draft, snapshot], n=8*16,
                    attrs={"p": p, "keys": tokens[max(0,p-2):p+1], "lookups": 8,
                           "row_payload_bytes": 34, "packing": "15 rows/sector; no crossings",
                           "hash": "fixture request IDs; exact prime/hash mapping is N3/N6 dependency"})
        sd = g.event(f"SD enqueue p{p}", "sd.issue", [req], resources=("CPU","SD"))[0]
        sectors = g.event(f"SD service p{p}", "sd.complete", [req],
                          [("sectors",4096,"RDRAM","auto")], [sd], resources=("SD",),
                          traffic={"sd_to_rdram": 4096, "rdram_write": 4096},
                          attrs={"sectors": 8, "transport": "serial baseline; BRAM/page mediation UNBOUND",
                                 "source": "symbolic Engram SD fixture", "coalescing_credit": 0})[1]
        engrows.append(g.cpu(f"Engram extract p{p}", "engram.extract", [sectors], n=1024,
                             attrs={"useful_row_bytes": 272, "q6_elements": 512}))
    early = []
    routes = [[None]*10 for _ in range(m)]
    routebuf = [[None]*10 for _ in range(m)]
    deltas = [[None]*m for _ in range(10)]
    for group in range(5):
        core = [g.pi(f"group{group} layer{l} core",875136,[constants],slot=f"core{l}") for l in range(2)]
        for loop in range(2):
            for local in range(2):
                layer = 2*group+local
                shared_outputs, ffn_inputs = [], []
                for p in range(m):
                    prefix = f"g{group}r{loop}l{local}p{p}"
                    x = g.cpu(prefix+" step embedding", "step.embed", [xs[p],constants], attrs={"step": group*4+loop*2+local})
                    norm = g.cpu(prefix+" attention norm", "norm.attention", [x,constants])
                    q = submatrix(g,prefix+" Q",core[local],0,512,512,[norm],[p])
                    q = g.cpu(prefix+" query RoPE / quantization", "rope.query", [q,snapshot],
                              attrs={"absolute_position":256+p,"query_elements":512,
                                     "includes":"accumulator dequantize, query RoPE, consumer quantization"})
                    if loop == 0:
                        kvo = submatrix(g,prefix+" KV",core[local],packed(512*512),256,512,[norm],[p])
                        rope = g.cpu(prefix+" RoPE / quant KV", "rope.kv", [kvo,snapshot], n=272,
                                     attrs={"absolute_position": 256+p, "sliding_window": context})
                        deltas[layer][p] = g.cpu(prefix+" speculative KV journal", "kv.append_provisional", [rope], n=272,
                                                 attrs={"layer": layer, "p": p, "committed_KV_unchanged": True})
                    readkv = g.cpu(prefix+" causal KV gather", "kv.read", [kv[layer]]+deltas[layer][:p+1], n=context*272,
                                   attrs={"base_rows_skipped": p+1, "base_rows_used": context-p-1,
                                          "provisional_rows": p+1, "future_rows_visible": 0,
                                          "kv_shared_across_loops": True})
                    score = g.cpu(prefix+" scores softmax context", "attention.softmax_context", [q,readkv],
                                  attrs={"heads": 8, "head_dim": 64, "context": context,
                                         "attention_macs": 2*8*64*context, "softmax_entries": 8*context})
                    attn = submatrix(g,prefix+" O",core[local],packed(512*512)+packed(256*512),512,512,[score],[p])
                    res = g.cpu(prefix+" attention residual", "residual.attention", [x,attn])
                    h = g.cpu(prefix+" FFN norm", "norm.ffn", [res,constants])
                    gate = submatrix(g,prefix+" shared gate/up",core[local],packed(655360),1408,512,[h],[p])
                    swiglu = g.cpu(prefix+" shared SwiGLU", "swiglu.shared", [gate], n=704*2)
                    down = submatrix(g,prefix+" shared down",core[local],packed(655360)+packed(1408*512),512,704,[swiglu],[p])
                    shared_outputs.append(g.cpu(prefix+" shared residual", "shared.early", [res,down]))
                    ffn_inputs.append(h)
                    if group == 0 and loop == 0 and local == 0:
                        early.append(g.cpu(prefix+" early route source", "route.early_norm", [shared_outputs[-1],constants]))
                if loop == 0:
                    for p in range(m):
                        if mode == "fixed":
                            source = draft
                            rid = (p*3+layer*7+1)%10
                        else:
                            source = state if p == 0 else early[p-1]
                            rid = (crc(g.oracle[source],g.buffers[source]["bytes"])+layer*7)%10
                        routebuf[p][layer] = g.cpu(f"route p{p} layer{layer}", "route.top1", [source,constants],n=8,
                                                  attrs={"route": rid, "position": p, "layer": layer,
                                                         "source_position": p-1,
                                                         "mode": mode,
                                                         "warning": "synthetic route arithmetic; no target-model trace"})
                        routes[p][layer] = rid
                # Single staging: load each distinct bank again at each loop.
                # Regroup within this layer/loop only; no unearned cross-loop cache.
                for expert in sorted({routes[p][layer] for p in range(m)}):
                    ps = [p for p in range(m) if routes[p][layer] == expert]
                    w = g.pi(f"expert layer{layer} e{expert} loop{loop}",495360,
                             [routebuf[p][layer] for p in ps],slot="expert")
                    gate = submatrix(g,f"expert gate/up l{layer}r{loop}e{expert}",w,0,1280,512,
                                     [ffn_inputs[p] for p in ps],ps)
                    gates = [gate] if len(ps) == 1 else gate
                    act = [g.cpu(f"expert SwiGLU l{layer}r{loop}e{expert}p{p}","swiglu.expert",[ga],n=640*2)
                           for p,ga in zip(ps,gates)]
                    down = submatrix(g,f"expert down l{layer}r{loop}e{expert}",w,packed(1280*512),512,640,act,ps)
                    downs = [down] if len(ps) == 1 else down
                    for p in ps:
                        xs[p] = g.cpu(f"MoE residual l{layer}r{loop}p{p}", "residual.moe", [shared_outputs[p],downs[ps.index(p)],routebuf[p][layer]],
                                      attrs={"position": p, "raw_gate": "fixture route record"})
                if group == 0 and loop == 0 and local == 0:
                    ew = g.cpu("Engram projection view", "view.weight", [constants],n=packed(1024*512),attrs={"asset":"Engram K/V"})
                    ekv = g.matrix("Engram fused K/V",ew,engrows,1024,512,list(range(m)))
                    for p in range(m):
                        xs[p] = g.cpu(f"Engram gate/residual p{p}", "engram.gate_residual", [xs[p],ekv[p]],attrs={"lane":p})
    finals = [g.cpu(f"final norm p{p}", "norm.final", [x,constants]) for p,x in enumerate(xs)]
    ha = g.pi("rank128 head A",packed(128*512),slot="head")
    ranks = g.matrix("head A",ha,finals,128,512,list(range(m)))
    ranks = [g.cpu(f"head rank activation p{p}","head.rank_quant",[ranks[p]],n=128*2,
                   attrs={"elements":128,"includes":"head-A accumulator epilogue and head-B input quantization",
                          "numerical_ABI":"UNBOUND_N1"}) for p in range(m)]
    best = [g.source(f"argmax initial incumbent p{p}",8,attrs={"score": "negative infinity", "tie": "lowest token id"}) for p in range(m)]
    for block in range(64):
        wb = g.pi(f"head B vocabulary block {block}",packed(256*128),slot="head",offset=block*packed(256*128))
        logits = g.matrix(f"head B block {block}",wb,ranks,256,128,list(range(m)))
        best = [g.cpu(f"argmax block {block} p{p}","head.argmax",[best[p],logits[p]],n=8,
                      attrs={"block":block,"vocab_first":block*256,"count":256,"tie":"lowest token id"}) for p in range(m)]
    predictions = [target_token(t) for t in tokens]
    accepted = 0
    while accepted < m-1 and tokens[accepted+1] == predictions[accepted]:
        accepted += 1
    committed = accepted+1
    verify = g.cpu("verify accepted prefix", "verify.prefix", best+[draft],n=4*m,
                   attrs={"predictions":predictions,"accepted_drafts":accepted,"committed_outputs":committed,
                          "outputs":predictions[:committed],"numeric_token_rule":"fixture recurrence, not transformer argmax"})
    repair = g.cpu("repair discard rejected suffix / retain pending correction", "repair.suffix",[verify,snapshot]+[b for row in deltas for b in row],n=1048,
                   attrs={"retained_input_rows_per_layer":committed,"discarded_rows_per_layer":m-committed,
                          "correction_is_pending_next_input":True,"eager_correction_forward":False,
                          "repair_target_forward_bytes":0})
    finalkv = [g.cpu(f"commit KV layer {l}", "commit.kv",[kv[l]]+deltas[l][:committed]+[repair],n=context*272,
                     attrs={"oldest_rows_evicted":committed,"newest_rows":committed,"layer":l}) for l in range(10)]
    commit = g.cpu("commit position history early-source ownership", "commit.state",[repair,state,early[committed-1]]+finalkv,n=1048,
                   attrs={"committed_outputs":committed,"absolute_next_input_position":256+committed,
                          "retained_route_source_position":committed-1})
    render = g.cpu("render committed fixture token IDs", "render",[verify,commit],n=4*committed,
                   attrs={"text":False,"fixture_only":True,"tokenizer_and_VI":"UNIMPLEMENTED_UNPRICED"})
    g.event("whole-step visible-output/drain fence", "step.end",[render,commit]+finalkv,
            deps=list(g.last_resource.values()),resources=("CPU","PI","SP","RSP","SD"),
            attrs={"render_fence":"fixture memory buffer only; not VI", "actual_committed_text_outputs":None})
    graph = g.finish()
    graph.update(routes=routes, input_ids=tokens, accepted_drafts=accepted,
                 fixture_committed_outputs=committed, actual_committed_text_outputs=None)
    return graph


class CheckError(ValueError):
    pass


def ancestors(graph):
    ancestry = {}
    for ev in graph["events"]:
        if any(d not in ancestry for d in ev["deps"]):
            raise CheckError("CYCLE_OR_FUTURE_DEPENDENCY: "+ev["id"])
        mask = 0
        for d in ev["deps"]:
            mask |= ancestry[d] | (1 << int(d[1:]))
        ancestry[ev["id"]] = mask
    return ancestry


def precedes(event_id, mask):
    return bool(mask & (1 << int(event_id[1:])))


def check(graph):
    """Partial-order lifetime and version checks; not just a serial index check."""
    anc = ancestors(graph)
    bufs = {b["id"]:b for b in graph["buffers"]}
    for ev in graph["events"]:
        for bid in ev["reads"]:
            b = bufs[bid]
            if not precedes(b["producer"], anc[ev["id"]]):
                raise CheckError("READ_BEFORE_PRODUCER: "+bid)
        if ev["kind"] == "pi.issue" and ev["name"].startswith("expert"):
            if not any(precedes(bufs[b]["producer"], anc[ev["id"]]) and
                       next(x for x in graph["events"] if x["id"] == bufs[b]["producer"])["kind"] == "route.top1"
                       for b in ev["reads"]):
                raise CheckError("ROUTE_NOT_READY: "+ev["id"])
        if ev["kind"] == "kv.read" and ev["attrs"]["future_rows_visible"]:
            raise CheckError("FUTURE_KV_VISIBLE")
    old = []
    for b in graph["buffers"]:
        if b["address"] % b["alignment"]:
            raise CheckError("MISALIGNED_BUFFER")
        for a in old:
            if overlap((a["address"],a["aligned_bytes"]),(b["address"],b["aligned_bytes"])):
                if a["last_use"] >= b["birth"]:
                    raise CheckError("LIVE_BUFFER_OVERWRITE: "+a["id"]+" -> "+b["id"])
                if any(not precedes(f, anc[b["write_start"]]) for f in a["release_fences"]):
                    raise CheckError("MISSING_OWNERSHIP_FENCE: "+a["id"]+" -> "+b["id"])
        old.append(b)
    return anc


def replay(graph, corrupt=False):
    """Immutable producer oracle vs reusable finite arena, all logical-byte CRCs."""
    check(graph)
    bufs = {b["id"]:b for b in graph["buffers"]}
    oracle, arena = {}, []
    comparisons = 0
    for ev in graph["events"]:
        expected, observed = [], []
        for bid in ev["reads"]:
            b = bufs[bid]
            expected.append(crc(oracle[bid],b["bytes"]))
            current = next((a for a in reversed(arena) if a[0] == bid), None)
            if current is None:
                raise CheckError("READ_OVERWRITTEN_VERSION: "+bid)
            observed.append(crc(current[1],b["bytes"]))
            comparisons += 1
        if observed != expected:
            raise CheckError("CRC_MISMATCH: "+ev["id"])
        eps = evaluate(ev,[oracle[b] for b in ev["reads"]],bufs)
        actual_patterns = [next(a[1] for a in reversed(arena) if a[0] == b) for b in ev["reads"]]
        aps = evaluate(ev,actual_patterns,bufs)
        for bid,ep,ap in zip(ev["writes"],eps,aps):
            b = bufs[bid]
            if f"{crc(ep,b['bytes']):08x}" != b["expected_crc32"]:
                raise CheckError("ORACLE_MANIFEST_MISMATCH: "+bid)
            oracle[bid] = ep
            arena = [a for a in arena if not overlap((a[2],a[3]),(b["address"],b["aligned_bytes"]))]
            if corrupt and ev["kind"] == "pi.complete":
                ap = bytes([ap[0]^1])+ap[1:]
                corrupt = False
            arena.append((bid,ap,b["address"],b["aligned_bytes"]))
    return dict(status="PASS", logical_read_crc_comparisons=comparisons,
                final_crc32=graph["buffers"][-1]["expected_crc32"],
                numerical_scope="bounded repeated-pattern byte machine only")


def pi_segments(length, start=0, max_segment=16384):
    """No presumed bank switch; symbolic local offset until N6 binds the source."""
    result = []
    while length:
        n = min(length,max_segment,65536-start%65536)
        result.append((start,n))
        start += n
        length -= n
    return result


def expand_microtrace(event):
    """Executable nested-body expansion; units remain bytes/MACs, not time."""
    t=event.get("microtrace",{})
    previous=None
    ordinal=0
    def node(kind,resources,byte_counts,addresses,macs=0):
        nonlocal ordinal,previous
        eid=event["id"]+f"/micro{ordinal:06d}"
        out=dict(id=eid,kind=kind,deps=[] if previous is None else [previous],
                 resources=resources,bytes=byte_counts,addresses=addresses,
                 macs=macs,duration={"status":"UNPRICED","ticks":None},
                 completion_fence=eid,owner="future guest; HOST fixture expansion only")
        ordinal+=1
        previous=eid
        return out
    if t.get("type")=="pi_segments":
        for offset,n in pi_segments(t["length"],event["attrs"]["offset"],t["max_segment_bytes"]):
            yield node("pi.segment_issue_complete",["CPU","PI"],{"pi_cart_to_rdram":n},
                       {"source":"symbolic_asset+"+str(offset),"destination":"reserved output buffer+"+str(offset-event["attrs"]["offset"])})
    elif t.get("type")=="q6_fixture_tiled_matrix":
        positions=t["positions"]
        for og in range(t["outrows"]//32):
            yield node("sp.metadata_issue_complete",["CPU","SP"],
                       {"sp_rdram_to_dmem":t["metadata_bytes_per_output_group"]},
                       {"DMEM":t["dmem_regions"]["metadata"]})
            for ig in range(t["incols"]//64):
                tile=og*(t["incols"]//64)+ig
                yield node("sp.weight_issue_complete",["CPU","SP"],{"sp_rdram_to_dmem":1032},
                           {"RDRAM_weight_offset":tile*1032,"DMEM":[0,1032]})
                yield node("sp.activation_issue_complete",["CPU","SP"],{"sp_rdram_to_dmem":128*len(positions)},
                           {"activation_input_column":ig*64,"DMEM":t["dmem_regions"]["activation"]})
                for p in positions:
                    yield node("q6_fixture.compute_group",["RSP"],{},
                               {"position":p,"output_row":og*32,"input_column":ig*64},2048)
            yield node("sp.output_issue_join_complete",["CPU","SP"],{"sp_dmem_to_rdram":128*len(positions)},
                       {"output_per_position_offset":og*128,"DMEM":t["dmem_regions"]["accumulator_output"]})


def interval_union(intervals):
    total, end = 0, None
    for a,b in sorted(intervals):
        if b < a:
            raise CheckError("NEGATIVE_INTERVAL")
        if end is None or a > end:
            total += b-a
        else:
            total += max(0,b-end)
        end = max(b,end if end is not None else b)
    return total


def wall_model(graph, durations=None):
    """Dependency-constrained model. Unknowns are not silently replaced by zero."""
    if durations is None or any(e["id"] not in durations or durations[e["id"]] is None for e in graph["events"]):
        return {"status":"INDETERMINATE","wall_ticks":None,"seconds":None,
                "reason":"all exact-candidate service durations UNPRICED",
                "recurrence":"finish[e] = duration[e] + max(finish[d] for d in deps[e])",
                "service_bound":"max(sum resource-exclusive service on each resource), dependency critical path",
                "denominator":"actual committed text output count unknown; fixture count is separate"}
    ends, spans = {},collections.defaultdict(list)
    for e in graph["events"]:
        start = max([0]+[ends[d] for d in e["deps"]])
        ends[e["id"]] = start+durations[e["id"]]
        for r in e["resources"]:
            spans[r].append((start,ends[e["id"]]))
    return dict(status="PARAMETERIZED_ONLY",wall_units=max(ends.values()),
                resource_busy_units={r:interval_union(s) for r,s in spans.items()},
                all_resource_interval_union_units=interval_union([i for s in spans.values() for i in s]),
                warning="caller units; structural tests use unitless costs, never N64 time")


def floor_verdict(seconds, actual_outputs, domain_valid):
    if not domain_valid or seconds is None or not actual_outputs or actual_outputs < 0:
        return "INDETERMINATE"
    return "REJECT_TIME_FLOOR" if seconds/actual_outputs > 1 else "NOT_KILLED_BY_FLOOR"


def summary(graph):
    totals=collections.Counter()
    for ev in graph["events"]:
        totals.update(ev["bytes"])
    unions=sum(len({r[l] for r in graph["routes"]}) for l in range(10))
    optimistic=8751360+1089792+495360*unions+272*graph["m"]
    return dict(m=graph["m"],context=graph["context"],mode=graph["route_mode"],
                rejection=graph["rejection"],events=len(graph["events"]),buffers=len(graph["buffers"]),
                fixture_committed_outputs=graph["fixture_committed_outputs"],actual_committed_text_outputs=None,
                bytes_and_work=dict(totals),expert_union_count=unions,
                optimistic_pi_payload_bytes=optimistic,
                optimistic_service_bound={"status":"INDETERMINATE","ticks":None,
                                          "reason":"no measured service maximum applicable to all candidate transfer classes"},
                explicitly_conditional_sensitivity={
                    "assumed_PI_bytes_per_second":11700000,
                    "optimistic_PI_payload_seconds":optimistic/11700000,
                    "executable_PI_payload_seconds":totals["pi_cart_to_rdram"]/11700000,
                    "source_domain":"T64-Q1 double-buffered pipeline; not transferred to candidate",
                    "valid_candidate_lower_bound":False,
                    "seconds_per_fixture_output":totals["pi_cart_to_rdram"]/11700000/graph["fixture_committed_outputs"],
                    "seconds_per_actual_committed_text_output":None},
                fixture_arena_peak_bytes=graph["fixture_arena_peak_bytes"],
                fixture_sum_live_peak_bytes=graph["fixture_sum_live_peak_bytes"],
                strict_fit="INDETERMINATE; fixture allocator, unresolved system terms",
                wall_model=wall_model(graph))


def self_tests(base):
    outcomes=[]
    def reject(name,mutate,expected):
        g=copy.deepcopy(base)
        mutate(g)
        try:
            replay(g)
        except CheckError as e:
            if expected not in str(e):
                raise
            outcomes.append({"test":name,"status":"PASS","detected":str(e)})
        else:
            raise AssertionError("counterexample not rejected: "+name)
    def overwrite(g):
        b=g["buffers"][1]; a=g["buffers"][0]
        b["address"]=a["address"]
    reject("live overwrite",overwrite,"LIVE_BUFFER_OVERWRITE")
    def missingroute(g):
        e=next(e for e in g["events"] if e["kind"]=="pi.issue" and e["name"].startswith("expert"))
        e["reads"]=[]
    reject("expert fetch without available route",missingroute,"ROUTE_NOT_READY")
    def futurekv(g):
        next(e for e in g["events"] if e["kind"]=="kv.read")["attrs"]["future_rows_visible"]=1
    reject("future attention state",futurekv,"FUTURE_KV_VISIBLE")
    def badcrc(g):
        g["buffers"][0]["expected_crc32"]="00000000"
    reject("wrong expected row CRC",badcrc,"ORACLE_MANIFEST_MISMATCH")
    try:
        replay(base,corrupt=True)
    except CheckError as e:
        assert "CRC_MISMATCH" in str(e)
        outcomes.append({"test":"PI payload bit flip","status":"PASS","detected":str(e)})
    else:
        raise AssertionError("CRC corruption survived")
    assert interval_union([(0,10),(5,15),(1,2),(20,24)])==19
    outcomes.append({"test":"overlap union, not sum of busy durations","status":"PASS"})
    for start in (0,16,65520,65536):
        ss=pi_segments(875136,start)
        assert sum(n for _,n in ss)==875136
        assert all(n<=16384 and a//65536==(a+n-1)//65536 for a,n in ss)
    outcomes.append({"test":"PI boundary split and byte conservation","status":"PASS"})
    assert wall_model(base)["wall_ticks"] is None
    unit=wall_model(base,{e["id"]:1 for e in base["events"]})
    assert unit["wall_units"]>=max(unit["resource_busy_units"].values())
    outcomes.append({"test":"unknown costs remain indeterminate; unitless model sanity","status":"PASS"})
    assert floor_verdict(1.01,1,True)=="REJECT_TIME_FLOOR"
    assert floor_verdict(1.01,1,False)=="INDETERMINATE"
    assert floor_verdict(2.0,2,True)=="NOT_KILLED_BY_FLOOR"
    assert floor_verdict(1.01,None,True)=="INDETERMINATE"
    outcomes.append({"test":"floor kill requires measured domain and actual committed denominator","status":"PASS"})
    # Repeated expert fetches preserve byte identity despite distinct scheduling dependencies.
    assets=collections.defaultdict(set)
    for ev in base["events"]:
        if ev["kind"]=="pi.complete" and ev["name"].startswith("expert"):
            key=re.sub(r" loop[0-9]+$","",ev["attrs"]["asset"])
            assets[key].add(next(b["expected_crc32"] for b in base["buffers"] if b["id"]==ev["writes"][0]))
    assert all(len(v)==1 for v in assets.values())
    rowgraph=Graph(2,128,"causal","all")
    row0=rowgraph.pi("input row p0",272,offset=73*272)
    row1=rowgraph.pi("input row p1",272,offset=73*272)
    assert rowgraph.buffers[row0]["expected_crc32"]==rowgraph.buffers[row1]["expected_crc32"]
    outcomes.append({"test":"immutable expert values across loop reloads","status":"PASS"})
    for ev in base["events"]:
        if ev.get("microtrace"):
            count=collections.Counter()
            macs=0
            for micro in expand_microtrace(ev):
                count.update(micro["bytes"])
                macs+=micro["macs"]
            for key,n in count.items():
                assert ev["bytes"][key]==n
            if ev["kind"]=="matrix.tiled":
                assert ev["bytes"]["macs"]==macs
    outcomes.append({"test":"expanded PI/SP/compute microtraces conserve every byte and MAC","status":"PASS"})
    tiny=Graph(2,128,"causal","all")
    w=tiny.source("lane-isolation weight",packed(32*64))
    a=[tiny.source(f"lane input {i}",128) for i in range(2)]
    tiny.matrix("lane isolation",w,a,32,64,[0,1])
    ev=next(e for e in tiny.events if e["kind"]=="matrix.tiled")
    original=[tiny.oracle[b] for b in ev["reads"]]
    changed=original.copy()
    changed[2]=bytes([changed[2][0]^1])+changed[2][1:]
    before=evaluate(ev,original,tiny.buffers)
    after=evaluate(ev,changed,tiny.buffers)
    assert before[0]==after[0] and before[1]!=after[1]
    outcomes.append({"test":"batch lanes do not consume another position's activation","status":"PASS"})
    p=bytes(range(32))
    for n in [0,1,31,32,33,65537]:
        assert crc(p,n)==zlib.crc32((p*((n+31)//32))[:n]) & 0xFFFFFFFF
    outcomes.append({"test":"logical-byte CRC tails against direct materialization","status":"PASS"})
    return outcomes


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=HERE/"results")
    ap.add_argument("--one",action="store_true")
    args=ap.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(HERE):
        raise SystemExit("output must remain in owned novel_n2_shadow_decoder directory")
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; tests=[]
    for context in ((256,) if args.one else (128,256)):
        for m in ((1,) if args.one else (1,2,4,8)):
            for mode in (("causal",) if args.one else ("fixed","causal")):
                g=build(m,context,mode,"all")
                verdict=replay(g)
                row={**summary(g),"replay":verdict}
                rows.append(row)
                dump(out/f"graph_ctx{context}_m{m}_{mode}.json",g)
                print(json.dumps({k:row[k] for k in ("m","context","mode","events","fixture_arena_peak_bytes")} | {"replay":"PASS"}),flush=True)
                if not tests:
                    tests=self_tests(g)
                for rejection in ("zero","middle"):
                    r=build(m,context,mode,rejection)
                    rr=replay(r)
                    rows.append({**summary(r),"replay":rr})
    dump(out/"summary.json",dict(labels=["HOST","ANALYTIC","UNCLEAN"],residuals=RESIDUALS,
                                  cases=rows,adversarial_tests=tests,
                                  strict_ledger={"context256_known_lower_bound_bytes":7966616,
                                                 "strict_budget_bytes":STRICT,
                                                 "over_budget_before_unknown_terms":369136,
                                                 "status":"REJECT_UNCHANGED_ADDITIVE_MEMORY_SCENARIO"},
                                  timing_verdict="INDETERMINATE; no valid candidate timing bound",
                                  kill_rules=["reject live overwrite", "reject route/data dependency violation",
                                              "reject measured-domain optimistic floor >1s/actual committed text output"],
                                  actual_candidate_kill_by_time="NOT_EVALUABLE"))
    print(json.dumps({"cases_passed":len(rows),"adversarial_tests_passed":len(tests),
                      "timing":"INDETERMINATE","physical_operations":0}),flush=True)


if __name__=="__main__":
    main()
