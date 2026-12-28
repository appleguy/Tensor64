"""Small CPU-only interface for causal v6 c128 page menus and exact ring replay."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from .tinybrain_v6 import CONSOLE_CONTEXT
from .v6_prefetch import propose, resolve
from .v6_prefetch_table import (LOOKUP, MATCH, PATCH, PROBE, RECENT, SAVE, Table,
                                footprint, storage)
from .v6_schedule import (LAYERS, PI_PAGE_BYTES, TOP, memory, profiles, read_trace)
from .v6_window import (DEPTH, TICKS, attention, calibrate, demand_model, ring_cuts, window)

BUDGETS = {pool: len(memory(pool == "bounded_usb")[1]) for pool in ("full_usb", "bounded_usb")}
SHARED = sum(storage(0)[key] for key in
             ("source_lba", "permanent_page_index", "temp_offsets", "chooser_work"))
STORAGE = dict(none=0, freq=96, prev=96+48, recent=96+RECENT*50,
               table32=sum(storage(32).values())-SHARED,
               table128=sum(storage(128).values())-SHARED, oracle=0)
METHODS = tuple(k for k in STORAGE if k != "oracle")


def codes(pairs):
    return [k*2+p for k, p in pairs]


def backfill(keys, static, fallback):
    out = []
    for key in keys:
        if key not in static:
            out.append(key*2)
        out.append(key*2+1)
    out.extend(v for v in fallback if v not in out)
    return out[:8]


def host(method, n, remap):
    """Build/patch speculative list. After confirmation, match ranks and map pages."""
    if not n:
        return 0
    return LOOKUP + n*(PATCH+remap) + TOP*MATCH + (TOP*PATCH if method == "prev" else 0)


def split_variant(variant):
    names = {"": 0, "_10": 1, "_20": 2}
    for name in ("resident1", "resident6"):
        if variant.startswith(name) and variant[len(name):] in names:
            return name, TICKS[names[variant[len(name):]]]
    raise ValueError("expected resident1 or resident6, optional _10 or _20")


class Model:
    def __init__(self, prompts, services, transport, *, media=None, host_qk=False, early=False,
                 wrap_cost=350, remap=PATCH, switch=0, second_page=0,
                 placement=None, phase_count=0, allocation_context=CONSOLE_CONTEXT):
        """Optional media maps profile -> count -> cumulative raw endpoints from TAIL."""
        self.base_rdram = footprint((8, 8, 8), 1, context=allocation_context)["rdram_bytes"]
        self.prompts = prompts
        self.services = {s.name: s for s in services}
        self.transport = transport
        self.media = media or {}
        self.host_qk = host_qk
        self.placement = placement
        self.phase_count = phase_count
        self.early = early
        self.wrap_cost, self.remap = wrap_cost, remap
        self.switch, self.second_page = switch, second_page
        if min(wrap_cost, remap, switch, second_page) < 0:
            raise ValueError("negative timing price")

    def fold(self, i, pins, *, exclude=None, oracle=False):
        """Fit on independent prompts. Never use the held-out outcome to emit a slate."""
        if i not in range(len(self.prompts)) or (exclude is not None and
                (exclude == i or exclude not in range(len(self.prompts)))):
            raise ValueError("invalid fold or exclusion")
        if len(pins) != LAYERS or any(type(m) is not int or m < 0 or m >> 24 for m in pins):
            raise ValueError("expected one bit mask of 24 keys per layer")
        static = [{k for k in range(24) if m >> k & 1} for m in pins]
        train = [step for j, seq in enumerate(self.prompts) if j not in (i, exclude)
                 for step in seq[1:]]
        if not train:
            raise ValueError("no training prompts")
        tables = {f"table{n}": Table(train, static, n) for n in (32, 128)}
        freq = []
        for layer, keys in enumerate(static):
            counts = Counter(k for s in train for k in s.layers[layer])
            freq.append(codes(propose([counts[k] for k in range(24)], keys, 8)))
        seq = self.prompts[i]
        previous = seq[0].layers
        recent = {}
        steps = []
        for index, step in enumerate(seq[1:], 1):
            token = step.input_id
            old_token, old_route = recent.get(token % RECENT, (None, None))
            selected = {name:t.lookup(token) for name,t in tables.items()}
            lookup = dict(none=0, freq=0, prev=SAVE, recent=PROBE+SAVE)
            lookup.update({name:PROBE*tag[2]+SAVE for name,tag in selected.items()})
            if oracle:
                lookup["oracle"] = 0
            top = 0
            layers = []
            for layer, keys in enumerate(static):
                base = freq[layer]
                slates = dict(none=[], freq=base, prev=backfill(previous[layer], keys, base),
                              recent=backfill(old_route[layer], keys, base) if old_token == token else base)
                extra = dict(none=0, freq=0, prev=0, recent=TOP*PATCH if old_token == token else 0)
                for name, table in tables.items():
                    slates[name] = codes(table.choose(selected[name], layer, top, 8))
                    extra[name] = TOP*PATCH if selected[name][0] == "recent" else 0
                group = step.layers[layer]
                if oracle:
                    slates["oracle"] = backfill(group, keys, base)
                    extra["oracle"] = 0
                layers.append(dict(slates=slates, extra=extra, keys=group))
                top = group[0]
            steps.append(dict(index=index, input_id=token, lookup=lookup, layers=layers))
            previous = step.layers
            recent[token % RECENT] = (token, previous)
            for table in tables.values():
                table.remember(token, previous)
        return dict(i=i, exclude=exclude, pins=tuple(pins), steps=steps, oracle=oracle)

    @lru_cache(None)
    def _demand(self, name, gate):
        return demand_model(self.services[name], gate, self.wrap_cost)

    @lru_cache(None)
    def _attention(self, name):
        return [attention(i, self.transport[name], host_qk=self.host_qk,
                          placement=self.placement, phase_count=self.phase_count) for i in range(LAYERS)]

    @lru_cache(None)
    def costs(self, variant, *, gate="band"):
        name, stress = split_variant(variant)
        prices = self._demand(name, gate)
        windows = [[window(self.services[name], plan, n, stress, early=self.early,
                           endpoints=self.media.get(name, {}).get(str(n)))
                    for n in range(9)] for plan in self._attention(name)]
        prefix = [prices(code)[0]["ticks"] + self.second_page *
                  sum(code//(3**r)%3 == 2 for r in range(TOP)) for code in range(81)]
        body = [[w["count"] + (self.switch if n else 0) for n,w in enumerate(row)] for row in windows]
        return dict(prefix=prefix, windows=windows, body=body, attention=self._attention(name),
                    storage=STORAGE, shared_bytes=SHARED, budgets=BUDGETS,
                    base_rdram=self.base_rdram+(self.placement.reserved if self.placement is not None else 0),
                    host={k:[host(k, n, self.remap) for n in range(9)] for k in STORAGE})

    def replay(self, fold, plan, variant):
        """Use prior published job positions until a prompt boundary, including wraps."""
        counts, methods = plan["counts"], plan["methods"]
        pool = plan["pool"]
        gate = plan.get("gate", "band")
        costs = self.costs(variant, gate=gate)
        name,stress = split_variant(variant)
        prices = self._demand(name, gate)
        entries = plan.get("entry_counts")
        if entries is not None and (self.placement is None or len(entries)!=len(fold["steps"])
                                    or any(type(v) is not int or v<0 for v in entries)):
            raise ValueError("need a VI placement and one entry Count per step")
        if (len(counts) != LAYERS or len(methods) != LAYERS or
                any(type(n) is not int or n not in range(9) or m not in STORAGE or (n and m=="none")
                    for n,m in zip(counts,methods))):
            raise ValueError("invalid plan")
        active = {m for m,n in zip(methods, counts) if n}
        if "oracle" in active and not (fold["oracle"] and plan.get("oracle",False)):
            raise ValueError("oracle must be explicit")
        static = [{k for k in range(24) if m >> k & 1} for m in fold["pins"]]
        pages = sum(map(len, static))+max(counts)
        ram = costs["base_rdram"] + (SHARED if active else 0) + sum(STORAGE[k] for k in active)
        if pages > BUDGETS[pool] or ram > 8 << 20:
            raise ValueError("capacity exceeded")
        sent = plan.get("first", 0)
        if type(sent) is not int or sent < 0:
            raise ValueError("invalid starting job")
        observed = sent
        records, totals, menus = [], [], []
        useful = wraps = issued = 0
        chosen = plan.get("counts_by_step", [counts]*len(fold["steps"]))
        for step, action in zip(fold["steps"], chosen, strict=True):
            if len(action) != LAYERS or any(type(n) is not int or not 0 <= n <= cap
                                            for n,cap in zip(action,counts)):
                raise ValueError("step exceeds planned reservation")
            used = {m for m,n in zip(methods,action) if n}
            # A dormant lookup can use the preceding position next step
            # only if its history was maintained while skipped.
            maintenance = sum(SAVE for m in active-used if m not in ("freq","oracle"))
            total = menu = maintenance + sum(step["lookup"][m] for m in used)
            if entries is not None:
                # Charge history maintenance at the end of the token. Probe
                # and selection work precede publication.
                saved = sum(SAVE for m in active if m not in ("freq","none","oracle"))
                origin = entries[len(records)]-saved
            layers = []
            for i,(n,m) in enumerate(zip(action, methods)):
                layer = step["layers"][i]
                program = layer["slates"][m][:n]
                if len(program) != n or len(set(program)) != n:
                    raise ValueError("invalid page slate")
                # A failed page-two integration falls back to demand. All
                # speculative jobs were still issued and must be observed.
                allowed = plan.get("allow_second", True)
                code, mask = resolve([divmod(v,2) if allowed or not v%2 else (-1,0)
                                      for v in program], static[i], layer["keys"])
                useful += mask.bit_count()
                issued += n
                start = sent
                if observed != sent:
                    raise ValueError("previous list still live")
                post = ring_cuts(sent, n) if n else []
                sent += n
                # Body ends after successful HEAD of the entire early list,
                # even when the last jobs are useless or late.
                observed += ((sent % DEPTH) - (observed % DEPTH)) % DEPTH
                if observed != sent:
                    raise ValueError("bad prefetch HEAD")
                demand, wrapped = prices(code, sent)
                extra = (len(post)>1)*self.wrap_cost + demand["ticks"] - prices(code)[0]["ticks"]
                wraps += wrapped + (len(post)>1)
                host_cost = costs["host"][m][n] + (layer["extra"][m] if n else 0)
                charge = costs["body"][i][n] + costs["prefix"][code] + host_cost
                menu += charge
                observed_window = costs["windows"][i][n]
                if entries is not None:
                    phase = origin+total+host_cost
                    if n:
                        phase += (self.services[name].post[0] + (len(post)>1)*self.wrap_cost
                                  - TOP*MATCH - n*self.remap)
                    body = attention(i,self.transport[name],host_qk=self.host_qk,
                                     placement=self.placement,phase_count=phase)
                    timed = window(self.services[name],body,n,stress,early=self.early,
                                   endpoints=self.media.get(name,{}).get(str(n)))
                    charge += timed["count"]-observed_window["count"]
                    observed_window = timed
                total += charge+extra
                sent += demand["jobs"]
                # The cached demand run checks every observation against its
                # issued count and can return only after the last reader.
                observed += demand["jobs"]
                layers.append(dict(code=code, requests=program, mask=mask, first=start,
                                   prefetch=post, observed_before_demand=start+n,
                                   posted=sent, peak=max(n,demand["peak"]), wraps=wrapped+(len(post)>1),
                                   posts=demand["posts"], late=observed_window["late"],
                                   blocked=observed_window["blocked"],
                                   host=host_cost, ticks=charge+extra))
                if entries is not None:
                    layers[-1].update(entry_count=phase, body=body["count"],
                                      wire_extra=sum(p["extra"] for p in body["transfers"]),
                                      ready=observed_window["ready"], polls=observed_window["polls"])
            records.append(layers)
            totals.append(total)
            menus.append(menu)
        return dict(ticks=totals, menu_ticks=menus, pages=pages, rdram=ram, wraps=wraps,
                    useful_bytes=useful*PI_PAGE_BYTES, wasted_bytes=(issued-useful)*PI_PAGE_BYTES,
                    layers=records, posted=sent, observed=observed)


def load(stream, evidence, *, wire_rates=None, **options):
    """Optional attention Count/byte sensitivities keyed by absolute fragment start."""
    evidence = Path(evidence)
    arms, _ = read_trace(stream)
    watch = json.loads((evidence/"chain-resident-watch-measured/comparison.json").read_text())
    resident = json.loads((evidence/"chain-resident-measured/comparison.json").read_text())
    services = profiles(watch, resident)
    raw = [c for c in resident["cases"] if c["arm"] == "resident"]
    transport = {s.name:calibrate(c,s) for s,c in zip(services,raw,strict=True)}
    if wire_rates is not None:
        for row in transport.values():
            row["wire_rates"] = dict(wire_rates)
    return Model(list(arms[8,"free"].values()), services, transport, **options)
