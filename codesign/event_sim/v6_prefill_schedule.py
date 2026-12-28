"""Conditional cold V8 prefill schedule through the first prediction.

The router releases one layer of one tile. The two cart destinations are
distinct from the two PI destinations in RDRAM. A carried PI read needs the
entire next band visible. Staged mode also uses later active-row boundaries
to join and reissue split commands into the same lease. CPU and RSP time
inside a consumer is charged once. No branch sees the next router's result.

Pass bindings(image_c_evidence_root) to broad64 over the in-memory route.
An empty costs mapping uses Q8 donor clocks. Each V6C replacement is a
resident lean Count wall per row and band including act DMA and final drain.
Its _act, _repack and _setup are separate PREP fields. This is timing on
frozen routes. V6C's quantized inputs to Q6 are not the FP32 host oracle.
"""
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from itertools import groupby
import json
from math import ceil, isfinite
from statistics import fmean, median

from . import v6_prefill_traffic as traffic, v6_tied as tied
from .v6_stream_price import PINS
from .pi_cuts import pi_cuts
from .tinybrain_v6 import (CONSOLE_CONTEXT, KV_BYTES_PER_POSITION, LAYERS,
                           TICK_HZ, TOP, W8_MMAC_S, dense_cart_placement)
from .v6_attention_price import interpolate
from .v6_consumer_pack import ACTIVATION, GATE, HEAD, KERNEL, SHAPES, embedding_pi
from .v6_consumer_pair import N as PAIRED_LENGTHS
from .v6_packed_experts import LAYOUT
from .v6_weight_layout import PAGE, SECTOR, ceil_bytes
from .v6_runtime_memory import ownership
from . import v6_projection as projection

MS = TICK_HZ // 1000
BATCHES = (*traffic.BATCHES, "full")
DONORS = ("resident1", "resident6")
MODES = ("serial", "overlap")
ROLES = ("gup4", "dn4", "dn6", "head6")
CART = dense_cart_placement()
SCRATCH_SPANS = traffic.SCRATCH_SPANS
WIDTH = 768
HEAD_BANDS = 250
HEAD_BYTES = HEAD
PI_CAP = 65536


def bindings(root):
    """Reduce local Image C evidence to a small JSON-safe donor packet."""
    from . import v6_discovery, v6_event_cost

    source = v6_discovery.inputs(root)
    rank = json.loads((root / "console-cycle-20261227/v6/rank/measured/comparison.json").read_bytes())
    head = json.loads((root / "projection-issue-20261227/full/fixed/measured/comparison.json").read_bytes())
    if not (rank["timing_usable"] and head["timing_usable"]):
        raise ValueError("unusable donor")
    clock = v6_event_cost.fit([v6_event_cost.observations(c) for c in rank["cases"]])
    states = [k for k in clock.gaps if isinstance(k, str)]
    gaps = {a: {b: clock.gap(a, b) for b in states} for a in ["begin", *states]}
    cases = [c for c in head["cases"] if c["mode"] == "p" and c["ok"]]
    if not cases or any(len(c["bands"]) != HEAD_BANDS for c in cases):
        raise ValueError("missing packet-head donor")
    # Diagnostic, instrumented control. Never add these windows to lean work.
    stamp_path = root / "console-cycle-20261227/search/c128/resource-limits/consumer/score.json"
    stamps = {}
    if stamp_path.is_file():
        for role, case in json.loads(stamp_path.read_bytes())["cases"].items():
            stamps[role] = dict(case["stamped_mean"], tiles=case["tiles"],
                                sp_in=case["sp_in"], sp_out=case["sp_out"],
                                first=fmean(t["reduce"] for t in case["first"]))
    return dict(services=source["services"], transport=source["transport"], stamps=stamps,
                gaps=gaps, reads=clock.read,
                head=dict(head6=round(fmean(b["compute"] for c in cases for b in c["bands"])),
                          head6_setup=round(fmean(c["kernel"]["total"] for c in cases)),
                          head6_act=head["vector_prep"]["total"] +
                          round(fmean(c["activation"]["total"] for c in cases)),
                          merge=round(fmean(c["global"]["total"] + c["global"]["gap"]
                                            for c in cases))))


def workspace(rows):
    """Increment over /Volumes/NVM/T64-build/tinybrain-v8-20261227/build/tinybrain_v8.map.

    The mixed build already reserves 32 token states and their V8 preparations,
    K/V, three score rows and one 104960 B band. Charge only extensions to
    those plus dedicated V6C scratch. Do not reclaim expired rows. The 3 MiB
    c128 envelope is a candidate, not a post-mount heap or stack high water.
    """
    if not 1 <= rows < CONSOLE_CONTEXT:
        raise ValueError("no room for first prediction")
    allocated = max(rows, traffic.TILE_ROWS)
    extra = dict(constants=961536, rows=(allocated-32)*22560,
                 v8_inputs=(allocated-32)*2*828, pi_second=104960, repack=HEAD_BYTES,
                 # Q4 gate/up and Q4 down dominate Q6. Reserve per-row alphas too.
                 act=allocated*(1600+1072), results=48*96 + 128*4)
    used = sum(ceil_bytes(n, 64) for n in extra.values())
    end, stack = 0x802a2228, 0x807f0000
    remaining = min(3*2**20, stack-ceil_bytes(end, 64)) - used
    return dict(allocated_rows=allocated, recompile=rows > 32, extra=extra,
                extra_free=remaining, fits=remaining >= 0,
                kv_bytes=KV_BYTES_PER_POSITION*CONSOLE_CONTEXT,
                tile_bytes=allocated*22560, linked_end=end, stack_boundary=stack,
                scores_bytes=1536, linked_slack=stack-end, added_bytes=used)


def _bands(bundle, offline, gate_layout):
    # Expert bands only. Projection packets are handled by the body calendar.
    block = 148 if offline else 144
    dn6 = bundle == 764928
    if not dn6 and bundle != 663552:
        raise ValueError("unrecognized compact expert")
    if gate_layout == "gate16" and offline:
        # Eight gate bands, then eight up bands. Both use the same physical
        # 64x768 invocation. The SwiGLU fence is after all sixteen.
        first = ("gate4", 16, GATE)
    elif gate_layout == "pair8":
        first = ("gup4", 8, 128*3*block)
    else:
        raise ValueError("expected offline gate16 or pair8")
    return (first,
            ("dn6" if dn6 else "dn4", 12, 64*2*(210 if dn6 else block)))


def plan(prompt_ids, groups, layout, *, batch=32, offline=False, gate_layout="pair8"):
    """Yield demands in C execution order with (position, rank) row bindings.

    Each band tuple is (consumer role, invocations per active row, PI bytes
    per band loaded once). Source sectors are relative to a compact expert
    region, layer then expert. gate16 follows the .9 source order. pair8
    requires a different export, interleaving G0 U0 G1 U1 G2 U2 per pair.
    No physical LBA is assumed.
    """
    native = traffic.prefill_traffic(prompt_ids, groups, layout, batch=batch)
    cursor, shapes = 0, []
    for bundle in layout["bundle_bytes"]:
        bands = _bands(bundle, offline, gate_layout)
        size = sum(count*size for role, count, size in bands)
        if size % SECTOR or not 5*PAGE < size <= 6*PAGE:
            raise ValueError("expected six whole-sector reads")
        shapes.append((cursor, size, bands))
        cursor += 24*size
    for start, stop, layer, active in traffic.route_tiles(len(prompt_ids), groups, batch):
        base, size, bands = shapes[layer]
        for index, (expert, rows) in enumerate(active):
            yield dict(start=start, stop=stop, layer=layer, expert=expert,
                       rows=rows, bands=bands, source_sector=(base + size*expert)//SECTOR,
                       cart=native["cart_stage_offsets"][index % 2], nbytes=size)


def q4_row_reuse(prompt_ids, groups, layout, *, batch=32):
    """SP traffic opportunity only. Hold both current activation slabs in DMEM.

    For each weight tile read bank t%2 twice, once per active row. Alternate
    output banks by row instead of weight. Thus one result can drain while
    the other row runs. Each row keeps its own reduction in slab order. Two
    rows times 24 tiles fit the 48 return slots. No third activation fits
    below 0xfa0 alongside both weights and outputs. Leave odd rows alone.
    """
    cases = {role:Counter() for role in ("gate4", "dn4")}
    for demand in plan(prompt_ids, groups, layout, batch=batch, offline=True,
                       gate_layout="gate16"):
        n = len(demand["rows"])
        for role, count, _ in demand["bands"]:
            if role not in cases:
                continue
            kind, rows, slabs = SHAPES[role]
            tiles = rows//8 * slabs
            weight, _, output, _, _ = KERNEL[kind]
            calls, pairs = n*count, (n//2)*count
            total = calls*(tiles*weight + slabs*ACTIVATION[kind])
            saved = pairs*tiles*weight
            cases[role].update(calls=calls, paired_groups=pairs, singles=(n%2)*count,
                               rsp_launches=calls*tiles, weight_dma_avoided=pairs*tiles,
                               sp_in_bytes=total, candidate_sp_in_bytes=total-saved,
                               saved_bytes=saved, sp_out_bytes=calls*tiles*output)
    return {role:dict(values) for role, values in cases.items()}


def _prices(donor, head, costs):
    """Fallbacks are Q8 band proxies and the shared tinybrain_v6 body priors."""
    sample = donor["consumer"]
    down = round(fmean(t for i, t in enumerate(sample) if i % 28 >= 16))
    projection = ceil(128*WIDTH*TICK_HZ/(1e6*W8_MMAC_S))
    us = lambda t: ceil(t*TICK_HZ/1e6)
    p = dict(gup4=round(2*fmean(t for i, t in enumerate(sample) if i % 28 < 16)),
             dn4=down, dn6=down, attn4=projection, attn8=projection,
             norm=us(215), rope_kv=us(180), residual_norm=us(375), router=us(2400),
             combine=us(480), gate=round(fmean(donor["gates"])), final_norm=us(160),
             embed=0, local_winner=0, **head)
    if "head6" in costs:
        # Packet Q8 includes a local winner. V6C emits logits only. A linked
        # .6 winner loop has 127 mandatory ten-instruction comparisons.
        p.update(head6_setup=0, head6_act=0, local_winner=635)
    for role in ROLES:
        for field in ("_setup", "_act", "_repack"):
            p.setdefault(role+field, 0)
    for key, value in costs.items():
        if key not in p or not isfinite(value) or value < 0:
            raise ValueError(f"invalid Count cost {key}")
        p[key] = value
    return p


@lru_cache(maxsize=2048)
def _pieces(address, size):
    return tuple(n for _, n in pi_cuts(address % PAGE, size, PAGE, cap=PI_CAP))


@lru_cache(maxsize=16)
def _expert_bands(bands):
    """First command is short as in K144. A consumer waits for the whole band."""
    size = sum(n*s for _, n, s in bands)
    # The second stream uses the transient decode slate. All prefill reads
    # join before decode can own those pages. Permanent prefixes stay valid.
    if any(base % PAGE or base+size > end for base, end in SCRATCH_SPANS):
        raise ValueError("two disjoint page-aligned prefill slots required")
    short = size - 5*PAGE
    offset = 0
    result = []
    for role, count, width in bands:
        stage = []
        for _ in range(count):
            fence = 1 + max(0, (offset + width - short + PAGE-1)//PAGE)
            stage.append((fence, _pieces(offset, width)))
            offset += width
        result.append((role, stage))
    return result


def _service(donor, line_rates):
    """One K144 donor row per demand modulo four, retaining short-job startup."""
    out = []
    for offset in range(0, 40, 10):
        dat = donor["dat"][offset:offset+10]
        full = median(dat[1:])
        setup = max(0, dat[0] - round(144*full/256))
        if line_rates:
            full = PAGE*MS/(1000*traffic.SD_MB_S)
            interior = [ceil(full)]*5
        else:
            interior = dat[1:6]
        out.append((setup, full, interior, donor["gaps"][offset:offset+6]))
    return out


class _Clock:
    """One host timeline. SD has its own raw clock. HEAD is sampled only at PI idle."""

    def __init__(self, model, cursor=0):
        self.m = model
        self.now = self.head = 0
        self.cursor = cursor
        self.starts, self.raw = [], []
        self.wall, self.stats = Counter(), Counter()
        self.previous = "begin"

    def charge(self, kind, count):
        self.now += count
        self.wall[kind] += count

    def enter(self, event):
        self.charge("host_gap", self.m.gaps[self.previous][event])
        self.previous = event

    def publish(self, i, size):
        if len(self.raw) != 6*i or len(self.raw) + 6 - self.head > 63:
            raise ValueError("descriptor order or capacity")
        self.enter("post")
        wrap = (self.cursor + len(self.raw)) % 64 + 6 > 64
        self.charge("publish", self.m.posts[i%3] + 350*wrap)
        self.stats["ring_splits"] += wrap
        setup, full, interior, gaps = self.m.sd[i%4]
        first = setup + round((size-5*PAGE)*full/PAGE)
        self.stats["sd_setup"] += setup
        self.stats["sd_bytes"] += size
        self.stats["sd_jobs"] += 6
        for cost, gap in zip((first, *interior), gaps, strict=True):
            start = self.now
            if self.raw:
                start = max(start, self.raw[-1]+gap)
                self.stats["sd_gap"] += max(0, start-max(self.now, self.raw[-1]))
            self.starts.append(start)
            self.raw.append(start+cost)
            self.stats["sd_dat"] += cost
        self.stats["inflight_max"] = max(self.stats["inflight_max"], len(self.raw)-self.head)

    def poll(self, reason):
        if self.head < len(self.raw):
            self.enter("read_"+reason)
            ticks = self.m.reads[reason]
            self.head = bisect_right(self.raw, self.now+ticks//2-self.m.visibility, self.head)
            self.charge("poll", ticks)
            self.stats["polls"] += 1

    def wait(self, need):
        if need <= self.head:
            return
        if need > len(self.raw):
            raise ValueError("unpublished demand")
        # Collapse identical failed retries. The guest never knows a DAT
        # endpoint. Its only test is the next periodic midpoint sample.
        wait_start = self.now
        first = self.m.gaps[self.previous]["idle"]
        delay = self.m.gaps["idle"]["idle"]
        read = self.m.reads["idle"]
        left = self.raw[need-1] + self.m.visibility - (self.now+first+read//2)
        repeats = max(0, ceil(left/(delay+read)))
        self.charge("idle_wait", first + delay*repeats)
        self.charge("idle_read", (repeats+1)*read)
        self.stats["polls"] += repeats+1
        self.previous = "idle"
        # The control envelope includes visibility delay and failed probes.
        # Count DAT as exposed only where a service interval intersects it.
        for i in range(bisect_right(self.raw, wait_start), len(self.starts)):
            if self.starts[i] >= self.now:
                break
            self.stats["sd_dat_wait"] += min(self.now, self.raw[i]) - max(wait_start, self.starts[i])
        self.head = bisect_right(self.raw, self.now-read+read//2-self.m.visibility, self.head)
        if self.head < need:
            raise ValueError("unobserved HEAD")

    def pi(self, size, cover=0):
        lead, wire, join = self.m.pi(size)
        hidden = min(wire, cover)
        self.charge("pi_host", lead+join)
        self.charge("pi_exposed", wire-hidden)
        self.stats["pi_hidden"] += hidden
        self.stats["pi_wire"] += wire
        self.stats["pi_bytes"] += size
        self.stats["pi_reads"] += 1

    def consume(self, role, count, pieces, expert, staged):
        """Return the number of next-band commands joined before slot reuse.

        Each issued PI request can interfere with its launching consumer
        once. A split command has its own LEN. No tax per subsequent row.
        A row-boundary join needs no knowledge of a future HEAD or PI end.
        """
        unit = self.m.cost[role]
        index = 0
        while count:
            carried = index < len(pieces)
            if expert:
                self.enter("carry" if carried else "consume")
            rows, delta = count, 0
            if carried:
                size = pieces[index]
                clock = self.m.paired.get(role)
                shape = "gate4" if role == "up4" else role
                if clock and size == clock["bytes"] == PAIRED_LENGTHS.get(shape):
                    delta = clock["work_delta"]
                    self.stats[role+"_matches"] += 1
                    self.stats[role+"_delta"] += delta
                    self.charge("paired_work_delta", delta)
                else:
                    self.stats[role+"_unmatched"] += 1
                if staged and index+1 < len(pieces) and unit:
                    # Static row chunk from the predicted wire clock. Wait
                    # for completion even if PI is late. Keep the original
                    # policy if no later row can cover another fragment.
                    wire = self.m.pi(size)[1]
                    rows = min(count, max(1, ceil((wire-delta)/unit)))
                self.pi(size, cover=unit*rows+delta)
                if index:
                    self.stats["extra_carries"] += 1
                    self.stats["extra_hidden"] += min(unit*rows+delta, self.m.pi(size)[1])
                index += 1
            # V6M is an idle-PI, two-row invocation with a single prime and
            # drain. Finish any carried read first, including the join. Do
            # not count rows preceding that fence as a reusable idle pair.
            pair=self.m.pair_clocks.get(role)
            if pair and rows>=2:
                first=min(rows,max(1,ceil((self.m.pi(size)[1]-delta)/unit))) if carried else 0
                pairs=(rows-first)//2
                if pairs:
                    if carried and first*unit+delta<self.m.pi(size)[1]:
                        raise ValueError("paired consumer launched before PI join")
                    self.stats[role+"_idle_pairs"]+=pairs
                    self.stats["pair_weight_bytes_saved"]+=pair["removed"]*pairs
                    self.stats["pair_wall_delta"]+=pairs*(pair["price"]-2*unit)
                    self.charge(role,pair["price"]*pairs)
                    rows_charged=rows-2*pairs
                else:
                    rows_charged=rows
            else:
                rows_charged=rows
            self.charge(role, unit*rows_charged)
            count -= rows
            if expert:
                self.poll("join" if carried else "consume")
        return index

    def stream(self, stage, role, count, first=None, staged=False, carried=0, refill=None):
        """Load once and reuse across rows. The last row fences slot reuse."""
        expert = first is not None
        repack = self.m.repack[role]
        for j, (need, pieces) in enumerate(stage):
            if expert:
                self.wait(first+need)
            for size in pieces[carried:]:
                if expert:
                    self.enter("sync")
                self.pi(size)
                if expert:
                    self.poll("pi")
            if refill and j+1 == len(stage):
                # All earlier fragments joined in consume() and all missing
                # suffixes joined above. No PI continuation owns this cart
                # slot. The final down band reads only the RDRAM lease.
                if (role not in ("dn4", "dn6") or first is None or need != 6
                        or self.head < first+6 or 6*refill[0] != first+12):
                    raise ValueError("premature scratch reuse")
                self.publish(*refill)
                self.stats["advanced_posts"] += 1
                self.stats["advanced_rows"] += count
            ready = j+1 < len(stage) and (not expert or self.head >= first+stage[j+1][0])
            self.charge("repack", repack)
            current = "up4" if role == "gate4" and j >= 8 and "up4" in self.m.paired else role
            carried = self.consume(current, count, stage[j+1][1] if ready else (), expert, staged)
            self.stats[current+"_loads"] += 1
            self.stats[current+"_calls"] += count


def _stage(address, size, bands):
    return [(0, _pieces(address + i*size, size)) for i in range(bands)]


class _Model:
    """Caches contain only relative-time schedules starting at empty queues."""

    def __init__(self, discovery, donor, costs, offline, line_rates, paired, gate_layout,
                 bank_savings=None, first_down=False, stream_panel=None, head_panel=None,
                 bank="d", last_only=False, advance=False, *, projection_clock=None,
                 signed_panel=None, signed_bank="d", pair_panel=None, pair_mode="reuse"):
        service = next(d for d in discovery["services"] if d["name"] == donor)
        self.gaps, self.reads = discovery["gaps"], discovery["reads"]
        self.visibility = service["visibility"]
        self.posts = service["post"][1::2]  # observed six-descriptor posts
        self.sd = _service(service, line_rates)
        self.cost = _prices(service, discovery["head"], costs)
        self.offline = offline
        self.paired = dict(paired["clocks"]) if paired else {}
        self.last_only = last_only
        self.advance = advance
        self.projection_clock=projection_clock
        self.pair_clocks={}
        self.stream_bank = bank if stream_panel else None
        self.head = tied.project(head_panel, base=CART["head"][0]) if head_panel else None
        if self.head and (not offline or self.head["stats"]["end"] > CART["head"][1]):
            raise ValueError("tied head layout is not available")
        self.stamps = discovery.get("stamps", {})
        self.traffic = {role:(s["tiles"], s["sp_in"], s["sp_out"])
                        for role, s in self.stamps.items()}
        for role, detail in (paired or {}).get("details", {}).items():
            raw = detail["raw"][0]
            self.traffic[role] = (raw["tiles"], raw["in"], raw["out"])
        self.gate = "gate4" if gate_layout == "gate16" else "gup4"
        for role, sample in self.paired.items():
            if (role not in PAIRED_LENGTHS or sample["idle"] <= 0
                    or sample["idle"] + sample["work_delta"] <= 0):
                raise ValueError("invalid paired work clock")
            self.cost[role] = sample["idle"]
        self.bank_savings = dict(bank_savings or {})
        self.first_down = first_down
        if (self.bank_savings or first_down) and (not paired or not offline or self.gate != "gate4"):
            raise ValueError("two-bank or first-down timing requires paired offline gate16")
        for role, saving in self.bank_savings.items():
            sample = self.paired.get(role)
            if (role not in ("gate4", "dn4") or not sample
                    or sample["bytes"] != PAIRED_LENGTHS[role]
                    or not isfinite(saving) or not 0 <= saving < sample["idle"]
                    or saving >= sample["idle"] + sample["work_delta"]):
                raise ValueError("invalid two-bank Q4 shape or saving")
            # A complete two-bank invocation still primes and drains once.
            # Its SP traffic, CPU reduction and overlaps are already included.
            self.cost[role] -= saving
        if self.gate == "gate4":
            if not offline or "gate4" not in self.paired:
                raise ValueError("gate16 requires offline packets and gate4 clocks")
            # The activation and Q4 IMEM loads are independent of band width.
            self.cost["gate4_setup"] = self.cost["gup4_setup"]
        if stream_panel:
            if (stream_panel.get("rom_zhash") != PINS["v6-bank-pi"]
                    or stream_panel.get("evidence") != "MEASURED-PHYS" or bank not in ("s","d")
                    or self.bank_savings or self.gate != "gate4"):
                raise ValueError("expected an active PI panel on 16 separate gate/up bands")
            for name in ("gate4", "up4", "dn4", "dn6"):
                clock = stream_panel["clocks"][name]["s" if name == "dn6" else bank]
                self.paired[name] = dict(clock, work_delta=round(clock["work_delta"]))
                self.cost[name] = round(clock["idle"])
                setup = stream_panel["details"][name]["prep"]
                self.cost[name+"_setup"] = setup["setup"]
                if name != "up4":
                    self.cost[("gup4" if name == "gate4" else name)+"_act"] = setup["act"]
            self.traffic["up4"] = self.traffic["gate4"]
        if signed_panel:
            if not stream_panel or signed_bank not in ("s","d"):
                raise ValueError("signed down clocks require the packet plan")
            projection.panel(signed_panel,"v6-signed-pi")
            sample=signed_panel["clocks"]["dn6"][signed_bank]
            prep=signed_panel["details"]["dn6/signed"]["prep"]
            self.cost.update(dn6=round(sample["idle"]),dn6_act=prep["act"],dn6_setup=prep["setup"])
            self.paired["dn6"]=dict(sample,work_delta=round(sample["work_delta"]))
        if pair_panel:
            projection.panel(pair_panel,"v6-prefill-pair")
            if not stream_panel or bank!="d" or pair_mode not in ("serial","reuse"):
                raise ValueError("two-row priming needs two Q4 banks")
            for role in ("gate4","up4","dn4"):
                self.pair_clocks[role]=dict(price=pair_panel["clocks"][role][pair_mode],
                        removed=pair_panel["metrics"][role+"_weight_bytes_removed"] if pair_mode=="reuse" else 0)
        self.reuse_head = "dn6" in costs and "head6" in costs
        self.repack = Counter() if offline else Counter(
            {role:self.cost[role+"_repack"] for role in ROLES})
        tr = discovery["transport"][donor]
        slope = MS/(1000*traffic.PI_MB_S) if line_rates else tr["slope"]

        @lru_cache(maxsize=2048)
        def pi(n):
            return tr["launch"], max(0, ceil(n*slope)-tr["after_length"]), tr["join"]

        self.pi = pi
        self.dense = lru_cache(maxsize=1024)(self._dense)
        self.experts = lru_cache(maxsize=1024)(self._experts)

    def _dense(self, layer, rows, staged, live_rows=None):
        """Q/K/V and O are separate chains on either side of live attention."""
        p = self.cost
        before, after = _Clock(self), _Clock(self)
        before.charge("norm", rows*p["norm"])
        # Q4_K Q,K,O and Q8_0 V. Same storage order as the reader.
        a4, a8 = 128*3*144, 128*24*34
        start = LAYOUT[0] + layer*(14*a4 + 2*a8)
        if start + 14*a4 + 2*a8 > LAYOUT[1]:
            raise ValueError("attention layout overlaps reclaimed prefixes")
        if live_rows is None:
            live_rows = rows
        if live_rows == rows:
            before.stream(_stage(start, a4, 8), "attn4", rows, staged=staged)
        else:
            if live_rows:
                before.stream(_stage(start, a4, 6), "attn4", live_rows, staged=staged)
            before.stream(_stage(start+6*a4, a4, 2), "attn4", rows, staged=staged)
        before.stream(_stage(start+8*a4, a8, 2), "attn8", rows, staged=staged)
        before.charge("rope_kv", rows*p["rope_kv"])
        # _turn inserts per-row reader work here. No PI, future KV entry
        # or guessed router decision crosses the causal attention fence.
        if live_rows:
            after.stream(_stage(start+8*a4+2*a8, a4, 6), "attn4", live_rows, staged=staged)
        for role in ("residual_norm", "router"):
            after.charge(role, live_rows*p[role])
        return before, after

    def _experts(self, bands, counts, cursor, mode):
        """A scratch owner releases its buffer only after its last PI join."""
        c = _Clock(self, cursor)
        size = sum(n*s for role, n, s in bands)
        stages = _expert_bands(bands)
        p = self.cost
        # First GUP after body work may require an IMEM load. Q4 down
        # shares its image. Every Q6 down switches images at both ends.
        active_code = None
        prep = sum(counts)//TOP * p["gup4_act"]
        if mode != "staged":
            c.charge("activation", prep)
        if mode != "serial":
            c.publish(0, size)
            c.publish(1, size)
        if mode == "staged":
            # Same activations once, still before their first use. Routes
            # already exist. No later layer's IDs or future KV are needed.
            c.charge("activation", prep)
        for i, count in enumerate(counts):
            early = self.advance and mode=="staged" and i+2 < len(counts)
            if mode == "serial":
                c.publish(i, size)
                c.wait((i+1)*6)
            for role, stage in stages:
                carried = 0
                if role != self.gate:
                    c.enter("gate")
                    # The final up call has joined. Both PI destinations are
                    # free. Weight bytes are independent of the gated input.
                    # Do not infer SD completion or apply a V6P work delta
                    # to the CPU-only SwiGLU and activation interval.
                    if self.first_down and mode == "staged" and c.head >= 6*i+stage[0][0]:
                        size0 = stage[0][1][0]
                        cover = count*(p["gate"]+p[role+"_act"])
                        c.enter("carry")
                        c.pi(size0, cover)
                        c.stats["first_down_carries"] += 1
                        c.stats["first_down_hidden"] += min(cover, self.pi(size0)[1])
                        carried = 1
                    c.charge("gate", count*p["gate"])
                    c.charge("activation", count*p[role+"_act"])
                    if carried:
                        c.poll("join")
                if active_code != role[-1]:
                    c.charge("setup", p[role+"_setup"])
                    active_code = role[-1]
                refill = (i+2,size) if early and role != self.gate else None
                c.stream(stage, role, count, 6*i, staged=mode == "staged", carried=carried,
                         refill=refill)
            # All output ranks are retained. The C-order expert sweep
            # finishes this expert before posting its same-slot successor.
            if not early and mode != "serial" and i+2 < len(counts):
                c.publish(i+2, size)
        if self.advance and mode=="staged" and c.stats["advanced_posts"]!=max(0,len(counts)-2):
            raise ValueError("missing last-join refill")
        if c.head != len(c.raw) or c.now < c.raw[-1]:
            raise ValueError("layer ends with unfinished SD or unread HEAD")
        c.enter("end")
        return c

    def readout(self, reuse_q6):
        c = _Clock(self)
        p = self.cost
        c.charge("final_norm", p["final_norm"])
        if self.head:
            stats = self.head["stats"]
            # The guest owns two aligned buffers throughout the turn. A
            # one-time claim and setup are external to the measured stream.
            c.charge("head_claim", stats["resident_claim"])
            c.charge("head_setup", stats["setup"])
            for key,value in self.head["terms"].items():
                c.charge("readout_"+key, value)
            c.stats.update(pi_reads=stats["requests"], pi_bytes=stats["pi_bytes"],
                           head6_calls=stats["requests"], head_tiles=stats["launches"],
                           head_pi_bytes=stats["pi_bytes"])
            return c
        c.charge("activation", p["head6_act"])
        if not reuse_q6:
            c.charge("setup", p["head6_setup"])
        c.stream(_stage(CART["head"][0], HEAD_BYTES, HEAD_BANDS), "head6", 1)
        c.charge("local_winner", HEAD_BANDS*p["local_winner"])
        c.charge("merge", p["merge"])
        return c


def _program(ids, groups, layout, batch, offline, gate_layout, last_only=False):
    """Compile shape-only cache keys after binding all original positions and ranks."""
    demands = plan(ids, groups, layout, batch=batch, offline=offline, gate_layout=gate_layout)
    layers = []
    for (start, stop, layer), items in groupby(
            demands, key=lambda d: (d["start"], d["stop"], d["layer"])):
        first = next(items)
        keep = last_only and layer == LAYERS-1
        if keep:
            counts = tuple(sum(pos == len(ids)-1 for pos, rank in d["rows"]) for d in (first,*items))
            counts = tuple(n for n in counts if n)
        else:
            counts = (len(first["rows"]), *(len(d["rows"]) for d in items))
        if sum(counts) != (int(stop==len(ids)) if keep else stop-start)*TOP:
            raise ValueError("lost routed row")
        layers.append((start, stop, layer, first["bands"], counts))
    return layers


def _resources(c):
    """Independent envelopes in Count. Stamped controls do not partition lean wall."""
    w, s = c.wall, c.stats
    out = Counter(pi_wire=s["pi_wire"], pi_hidden=s["pi_hidden"],
                  sd_service=s["sd_dat"], sd_hidden=s["sd_dat"]-s["sd_dat_wait"],
                  cpu_body=sum(w[k] for k in ("norm", "rope_kv", "residual_norm", "router",
                               "gate", "activation", "combine", "final_norm", "qk", "soft",
                               "av", "embed", "merge", "local_winner", "repack")),
                  cpu_control=sum(w[k] for k in ("pi_host", "publish", "poll", "host_gap",
                                                   "idle_wait", "idle_read")),
                  mixed_projection=w["attn4"]+w["attn8"], paired_delta=w["paired_work_delta"])
    if c.m.projection_clock:
        out["cpu_body"]+=w["body_prepare"]+w["body_setup"]+w["v_scatter"]
        out["rsp_launches"]+=s["attn4_calls"]*24
        out["sp_in_bytes"]+=s["attn4_calls"]*(24*1152+3*528)
        out["sp_out_bytes"]+=s["attn4_calls"]*24*64
        if c.m.projection_clock["value"] in ("rsp","a12"):
            out["rsp_launches"]+=s["attn8_calls"]*24
            out["sp_in_bytes"]+=s["attn8_calls"]*(24*2048+3*512)
            out["sp_out_bytes"]+=s["attn8_calls"]*24*256
    out["sp_in_bytes"]-=s["pair_weight_bytes_saved"]
    for role in (c.m.gate, "up4", "dn4", "dn6", "head6"):
        calls = s[role+"_calls"]
        if role=="head6" and c.m.head:
            out["rsp_launches"] += s["head_tiles"]
            out["sp_in_bytes"] += s["head_tiles"]*1664 + calls*3*288
            out["sp_out_bytes"] += s["head_tiles"]*32
            out["unstamped_consumer"] += w["readout_consumer"]
            out["head_pi_bytes"] = s["head_pi_bytes"]
            continue
        if role in c.m.traffic:
            tiles, rx, tx = c.m.traffic[role]
            out["rsp_launches"] += calls*tiles
            out["sp_in_bytes"] += calls*rx
            out["sp_out_bytes"] += calls*tx
        if c.m.stream_bank and role in ("gate4","up4","dn4","dn6"):
            out["unstamped_consumer"] += w[role]
            continue
        if role in c.m.bank_savings:
            # A diagnostic against the idle service baseline, never a second
            # credit to wall. The .6 stage breakdown predates two-bank DMA.
            out[role+"_bank_saved"] = calls*c.m.bank_savings[role]
            out["unstamped_consumer"] += w[role]
            continue
        measured = c.m.paired.get(role)
        if measured and "activation_dma" in measured:
            out["paired_sp_activation"] += calls*measured["activation_dma"]
            out["paired_cpu_drain"] += calls*measured["drain"]
        stamp = c.m.stamps.get(role)
        if not stamp:
            out["unstamped_consumer"] += w[role]
            continue
        # From the stamped guest: weight and output helpers block the CPU.
        # The RSP lower interval starts after launch and spans only reduction
        # and join. Subtract join and the empty first reduction for a floor.
        reduce = stamp["reduce"]-stamp["first"]
        out["stamp_wall"] += calls*stamp["wall"]
        out["stamp_sp_helpers"] += calls*(stamp["in"]+stamp["out"]+stamp["activation_dma"])
        out["stamp_cpu_reduce"] += calls*(reduce+stamp["final_drain"])
        out["stamp_cpu_join"] += calls*stamp["wait"]
        out["stamp_rsp_lo"] += calls*stamp["execution_lo"]
        out["stamp_rsp_hi"] += calls*stamp["execution_hi"]
        out["stamp_cpu_rsp_hidden_lo"] += calls*max(0, stamp["execution_lo"]-stamp["wait"]-stamp["first"])
        out["stamp_cpu_rsp_hidden_hi"] += calls*min(reduce, stamp["execution_hi"])
    return dict(out)


def _turn(ids, program, reader, model, mode):
    c = _Clock(model)
    cursor = peak = 0

    def include(part):
        nonlocal peak
        c.wall.update(part.wall)
        c.stats.update(part.stats)
        peak = max(peak, part.stats["inflight_max"])
        c.now += part.now

    for start, stop, layer, bands, counts in program:
        rows = stop-start
        if layer == 0:
            # The tied table is aligned in groups of eight. Charge every
            # lookup separately even when two prompt IDs coincide.
            for token in ids[start:stop]:
                if model.head:
                    pieces = (n for _, n in tied.gather(CART["head"][0], token))
                elif model.offline:
                    tiles = embedding_pi(CART["head"][0], token)
                    pieces = (size for tile in tiles for _, size in tile)
                else:
                    pieces = _pieces(CART["head"][0] + (token//8)*5040, 5040)
                for size in pieces:
                    c.pi(size)
                    c.stats["embedding_reads"] += 1
                c.charge("embed", model.cost["embed"])
        live_rows = sum(counts)//TOP
        if model.projection_clock:
            p=model.cost
            host=dict(norm=p["norm"],rope_and_kv=p["rope_kv"],residual_norm=p["residual_norm"],router=p["router"])
            prices=[reader[stop][i]-reader[stop-live_rows][i] for i in range(3)]
            proj=projection.projection(model.projection_clock,layer,model.pi,rows,live_rows,prices,host,
                                       start_pos=start)
            for term,ticks in proj["wall"].items():
                c.charge({"softmax":"soft","rope_and_kv":"rope_kv"}.get(term,term),ticks)
            c.stats.update(proj["stats"])
        else:
            before, after = model.dense(layer, rows, mode == "staged", live_rows)
            include(before)
            for i, term in enumerate(("qk", "soft", "av")):
                c.charge(term, reader[stop][i]-reader[stop-live_rows][i])
            include(after)
        if counts:
            include(model.experts(bands, counts, cursor % 64, mode))
        cursor += 6*len(counts)
        # Per-row FP32 sum over the retained slots in original rank order.
        c.charge("combine", live_rows*model.cost["combine"])
    include(model.readout(bands[-1][0] == "dn6" and model.reuse_head))
    c.stats["inflight_max"] = peak
    rows = len(ids)
    tiles = len(program)//LAYERS
    body_bytes=projection.LAYER*LAYERS if model.projection_clock else 11796480
    expected = 5040*rows + body_bytes*tiles + c.stats["sd_bytes"] + 20160000
    visits = rows*LAYERS
    if model.last_only:
        expected -= (tiles-1)*12*(2*projection.Q4 if model.projection_clock else 55296)
        visits -= rows-1
    expected_bands = model.head["stats"]["requests"] if model.head else HEAD_BANDS
    if (c.now != sum(c.wall.values()) or c.stats["pi_bytes"] != expected
            or c.stats["sd_jobs"] != cursor or peak > 12
            or c.stats["pi_hidden"] + c.wall["pi_exposed"] != c.stats["pi_wire"]
            or c.stats["sd_dat"] + c.stats["sd_gap"] > c.now
            or 2*c.stats["gup4_calls"] + c.stats["gate4_calls"] + c.stats["up4_calls"] != 16*visits*TOP
            or c.stats["dn4_calls"] + c.stats["dn6_calls"] != 12*visits*TOP
            or c.stats["head6_calls"] != expected_bands):
        raise ValueError("prefill schedule did not close")
    return dict(count=c.now, ms=c.now/MS, rows=rows, tiles=tiles, readout_index=rows-1,
                readout_count=model.head["count"] if model.head else None,visits=visits,
                wall=dict(c.wall), counters=dict(c.stats), resources=_resources(c),
                sd_wait_count=c.wall["idle_wait"] + c.wall["idle_read"])


def _reader(physical, n):
    times = [(0, 0, 0)]
    for live in range(1, n+1):
        qkv = interpolate(physical, "grouped", live)
        times.append(tuple(x+y for x, y in zip(times[-1], qkv, strict=True)))
    return times


def _summary(rows):
    def average(field):
        keys = set().union(*(r[field] for r in rows))
        return {k:fmean(r[field].get(k, 0) for r in rows) for k in sorted(keys)}
    return dict(mean_ms=fmean(r["ms"] for r in rows),
                mean_count=fmean(r["count"] for r in rows),
                mean_sd_wait_count=fmean(r["sd_wait_count"] for r in rows),
                mean_wall=average("wall"), mean_counters=average("counters"),
                mean_resources=average("resources"))


def _run(prompts, routes, layout, physical, costs, discovery, batches, donors,
         offline, line_rates, paired, gate_layout, bank_savings, first_down,
         stream_panel=None, head_panel=None, bank="d", last_only=False, advance=False, **options):
    max_rows = max(map(len, prompts.values()))
    reader = _reader(physical, max_rows)
    if gate_layout is None:
        gate_layout = "gate16" if offline and paired else "pair8"
    modes = (*MODES, "staged") if paired else MODES
    models = {d:_Model(discovery, d, costs, offline, line_rates, paired, gate_layout,
                       bank_savings, first_down, stream_panel, head_panel, bank, last_only, advance, **options)
              for d in donors}
    summary, turns, memory = {}, {}, {}
    for batch in batches:
        key = str(batch)
        memory[key] = workspace(max_rows if batch == "full" else min(max_rows, batch))
        if (options.get("projection_clock") or {}).get("prompt_value"):
            budget=memory[key]
            colors=projection.color_pages(max_rows if batch=="full" else min(max_rows,batch))
            budget["value_colors"]=colors
            budget["extra"]["value_pages"]=colors["bytes"]
            budget["added_bytes"]+=colors["bytes"]
            budget["extra_free"]-=colors["bytes"]
            budget["fits"]=budget["extra_free"]>=0
        if not memory[key]["fits"]:
            raise ValueError(f"insufficient recovered workspace for {batch}")
        if head_panel:
            memory[key]["phases"]=ownership(memory[key],offline=offline)
        summary[key] = {}
        turns[key] = {d:{} for d in donors}
        for name, ids in prompts.items():
            program = _program(ids, routes[name], layout, batch, offline, gate_layout, last_only)
            for donor, model in models.items():
                turns[key][donor][name] = {mode:_turn(ids, program, reader, model, mode)
                                           for mode in modes}
        for donor in donors:
            panel = turns[key][donor].values()
            summary[key][donor] = {mode:_summary([r[mode] for r in panel]) for mode in modes}
    result = dict(evidence="SIM-CONDITIONAL", hz=TICK_HZ, offline=offline,
                cart=dict(attention=options["projection_clock"]["placement"] if options.get("projection_clock")
                          else LAYOUT, prefill_slots=SCRATCH_SPANS),
                gate_layout=gate_layout, paired=bool(paired),
                paired_rom=paired.get("rom_zhash") if paired else None,
                line_rates=line_rates, memory=memory, summary=summary, turns=turns,
                costs={k:m.cost for k, m in models.items()},
                limits=[
                    "Warm dense cart and FP32 constants, cold sector-aligned experts. No boot or SD mount.",
                    "Serial waits for six jobs. Overlap stages the next expert after routing. All modes carry PI.",
                    "Staged moves gate input prep after the first two posts and joins split PI at row fences.",
                    "gate16 follows eight gate then eight up bands. pair8 requires a separately interleaved export.",
                    "K144 first-job residual, six-job posts, idle retries and PI launch/join transfer to new cuts.",
                    "HEAD visibility lag is a model value. SI, VI contention and new cache effects unmeasured.",
                    "Paired idle plus signed work change only on a matching role and command length, once per carry.",
                    "Unmatched PI interference, split reissue overhead beyond existing gap prices and Q6 accuracy unknown.",
                    "SD hidden excludes DAT inside idle retries. PI hidden counts concurrent consumer windows.",
                    "CPU body and control are modeled envelopes. Stamp fields are separate .6 diagnostic windows.",
                    "Gate16 has no stamped breakdown. SP helper time includes host work. Exclusive engine busy is unknown.",
                    "SP bytes and launches cover only V6C packets, excluding IMEM. Paired activation and drain are nested.",
                    "Q/K/O and V projection, norms, RoPE, router, combine and winner use conditional priors.",
                    "No embedding CPU gather price unless supplied. Offline export outside the interval.",
                ])
    if stream_panel:
        result.update(stream_rom=stream_panel["rom_zhash"],bank=bank)
    if head_panel:
        result["head"] = models[donors[0]].head
        result["limits"].append("Projected 104-row stream includes winner and all PI. PI wire and hidden counters exclude that stream.")
    result["last_only"] = last_only
    clock=options.get("projection_clock")
    if clock and "prompt_value" in clock:
        # Compare the common decode path and report prefill-only work next
        # to the prompt schedule. The guided and fixed arms share this debit.
        clock=dict(clock)
        result["prompt_value"]=clock.pop("prompt_value")
    result["projection"]=clock
    if result["projection"]:
        result["limits"].append("Exact Q4 V6D band clocks and ordered V "+result["projection"]["value"]+
                                ". At unmatched lengths apply no active delta. CPU dispatch held through consumer.")
    if options.get("signed_panel"):
        result["signed_rom"]=options["signed_panel"]["rom_zhash"]
        result["signed_bank"]=options.get("signed_bank","d")
    if options.get("pair_panel"):
        result["pair_rom"]=options["pair_panel"]["rom_zhash"]
        result["pair_mode"]=options.get("pair_mode","reuse")
    result["advance"] = advance
    if bank_savings:
        result["bank_savings"] = dict(bank_savings)
        result["limits"].append(
            "Two-bank PI-idle savings per Q4 invocation. Gate4 covers eight gate bands and proxies "
            "eight up bands. Matching single-bank PI deltas remain conditional. No dual-bank stage stamps.")
    if first_down:
        result["first_down"] = True
        result["limits"].append(
            "Staged may carry the first visible down PI piece under CPU gating and prep. "
            "Additional CPU/PI contention here is unmeasured.")
    return result


def schedule(prompt_ids, groups, layout, physical, costs, *, discovery,
             batch=32, donors=DONORS, offline=False, line_rates=False, paired=None,
             gate_layout=None, bank_savings=None, first_down=False, stream_panel=None,
             head_panel=None, bank="d", last_only=False, advance=False, **options):
    """Single prompt. Same schema as broad64 with the single turn named prompt."""
    return _run({"prompt":prompt_ids}, {"prompt":groups}, layout, physical, costs,
                discovery, (batch,), donors, offline, line_rates, paired, gate_layout,
                bank_savings, first_down, stream_panel, head_panel, bank, last_only, advance, **options)


def broad64(tape, trace, layout, physical, costs, *, discovery, batches=BATCHES,
            donors=DONORS, offline=False, line_rates=False, paired=None, gate_layout=None,
            bank_savings=None, first_down=False, stream_panel=None, head_panel=None,
            bank="d", last_only=False, advance=False, **options):
    """Text streams as in v6_prefill_traffic. Pass the attention score and V6C costs.

    offline=True stores expert Q4 at 148 bytes, pretransposes Q6 and removes
    all host repacks. line_rates=True changes PI/SD slopes to 51.10/23.11
    decimal MB/s, retaining startup, controller, visibility and job gaps.
    paired takes the .15 Count score. Its default offline order is gate16.
    Use gate_layout="pair8" for the separate interleaved control.
    bank_savings optionally subtracts PI-idle Count per gate4 or dn4 call.
    first_down permits staged to prefetch the first down piece during SwiGLU.
    """
    prompts = traffic.read_prompts(tape)
    if set(prompts) != {f"b{i:02d}" for i in range(1, 65)}:
        raise ValueError("expected all 64 Broad64 turns")
    return _run(prompts, traffic.read_step_zero(trace, prompts), layout, physical,
                costs, discovery, batches, donors, offline, line_rates, paired, gate_layout,
                bank_savings, first_down, stream_panel, head_panel, bank, last_only, advance, **options)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.4

