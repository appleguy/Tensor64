"""Native V8 Image C SD list scatter into existing fixed-pin page tails.

Run from the repository with python -m codesign.event_sim.v8_sd_scatter
SCHEDULE MAP. The printed descriptor manifest is for an offline replay only.
Every group drains before reuse, so the counts do not assume any overlap.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from . import v8_sd_answer as native
else:
    import v8_sd_answer as native

SECTOR = native.SECTOR
PAGE = 128 * 1024
ROW = 2048
LBA = 15668224
EXPERT = {"gate", "up", "down"}
SMALL = {"router", "attention_norm", "ffn_norm", "output_norm"}
FIXED = {"head", "q", "k", "v", "o"}


def requests(schedule, vocabulary):
    case = schedule["case"]
    prompt, predictions = schedule["prompt"], schedule["predictions"]
    def csv(seq):
        return ",".join(map(str, seq))
    tape = f"PROMPT\t{case}\t{csv(prompt)}\nOUT\t{case}\t{csv(predictions)}"
    routes = []
    for i, (token, pred, groups) in enumerate(zip(
            [prompt[-1], *predictions[:-1]], predictions, schedule["native_routes"], strict=True)):
        ids = csv(e for group in groups for e in group)
        routes.append(f"STEP\t{case}\t4\tfree\t{i}\t{token}\t{pred}\t{ids}")
    return native.stages(tape, "\n".join(routes), case, vocabulary)


def holes(manifest):
    low, high = manifest["conditional_grant"]
    scratch = manifest["scratch"]
    if ((low, high) != (0x800000, 0x3800000) or manifest["page_B"] != PAGE
            or manifest["file_B"] != native.BYTES or len(scratch) != 2
            or len(manifest["manifest"]) != 394 or any(a % PAGE for a in scratch)
            or any(a < high and b > low for a,b,_ in manifest["reservations"])):
        raise ValueError("wrong conditional lease")
    occupied = [(a, PAGE) for a in scratch]
    fixed = {}
    for row in manifest["manifest"]:
        a, n, sector = row["offset"], row["sectors"], row["file_sector"]
        k = (row["item"], sector, n)
        if k in fixed or sector < 0 or (sector+n-1)*SECTOR >= native.BYTES:
            raise ValueError("bad pin key")
        fixed[k] = [(a, n)]
        occupied.append((a, n * SECTOR))
    cursor = low
    gaps = []
    for a, size in sorted(occupied) + [(high, 0)]:
        if (a < cursor or a % SECTOR or a + size > high or
                (size and (size <= 0 or a // PAGE != (a+size-1) // PAGE))):
            raise ValueError("overlap or seam")
        while cursor < a:
            end = min(a, (cursor // PAGE + 1) * PAGE)
            gaps.append((cursor, (end-cursor)//SECTOR))
            cursor = end
        cursor = a + size
    return fixed, gaps


def take(gaps, sectors, align=False, half=False):
    """Consume a best fit, otherwise the widest remaining gap. Never cross pages."""
    out = []
    while sectors:
        if not gaps:
            raise ValueError("arena exhausted")
        # Two long spans can each fit in two visits when a 256-sector
        # gap supplies 128 sectors to each, leaving their tails in holes.
        def priority(gap):
            a,n = gap
            return (n < sectors, n if n >= sectors else -n, a % ROW if align else 0, a)
        a,n = min(gaps, key=priority)
        gaps.remove((a,n))
        used = min(n, sectors, 128 if half and n >= 128 and sectors > 128 else n)
        # Right-justify if this keeps a short transfer in fewer 2 KiB rows.
        pad = n-used if align and (a+(n-used)*SECTOR) % ROW < a % ROW else 0
        if pad:
            gaps.append((a, pad))
        elif n > used:
            gaps.append((a + used*SECTOR, n-used))
        out.append((a + pad*SECTOR, used))
        sectors -= used
    return out


def owner(item, first):
    for layer,(down, t) in enumerate(native.model_layout()[2]):
        size = 768*down if item == "down" else 512*432
        e = (first-t[item])//size
        if 0 <= e < 24:
            return layer,e
    raise ValueError("unmapped expert")


def select(prompt_groups, quota):
    # Same per-layer prefix quotas and count/ID ties as prompt_admissions.
    chosen = set()
    for layer in range(12):
        rows = prompt_groups[layer::12]
        if layer == 11:
            rows = rows[-1:]
        counts = Counter(e for row in rows for e in row)
        n = quota//12 + (layer < quota%12)
        chosen.update((layer, e) for e in sorted(counts, key=lambda e: (-counts[e], e))[:n])
    return chosen


def operations(req, pieces, hit, trim, cap):
    """Yield SD list words or a hit and a source slice for the PI landing."""
    first = req.offset//SECTOR
    skip = req.offset % SECTOR if trim else 0
    length = req.size if trim else sum(n*SECTOR for _,n in pieces)
    consumed = wrote = 0
    for a,n in pieces:
        while n:
            take_n = min(n,cap)
            if not 1 <= take_n <= 256 or a % SECTOR or a//PAGE != (a+take_n*SECTOR-1)//PAGE:
                raise ValueError("unencodable list job")
            sd = None if hit else [(take_n-1)*16+5, a, take_n*SECTOR, LBA+first+consumed//SECTOR]
            start = max(consumed, skip)
            end = min(consumed+take_n*SECTOR, skip+length)
            if end <= start:
                raise ValueError("empty PI fragment")
            pi = [0x10000000+a+start-consumed, wrote, end-start]
            if trim and any(x % 16 for x in pi):
                raise ValueError("cache line crosses a landing")
            yield sd, pi
            wrote += end-start
            consumed += take_n*SECTOR
            a += take_n*SECTOR
            n -= take_n
    if wrote != length or consumed != ((req.offset%SECTOR+req.size+511)//512)*512:
        raise ValueError("incomplete landing")


def rows_touched(addr, size):
    return (addr % ROW + size + ROW - 1)//ROW


def replay(schedule, manifest, quota, small, align=False, cap=128, export=False, pin=True, half=False, check=None):
    if cap != 128:
        raise ValueError("test reserves two guarded 128-sector landings")
    pins, gaps = holes(manifest)
    chosen = select(schedule["native_routes"][0], quota)
    vocab = dict(blocks=[], pieces={str(x):(0,0) for x in schedule["predictions"]})
    scores = defaultdict(Counter)
    valid, bindings, witness = {}, {}, []
    expert_hits = defaultdict(set)
    # Per-sector source oracle independent of the PI cut positions.
    backing = {}
    slots = manifest["scratch"]
    ordinal = 0
    for req, (first, _) in requests(schedule, vocab):
        if req.stage == "init" or req.stage.startswith("piece"):
            continue
        a = req.offset//SECTOR
        n = (req.offset%SECTOR+req.size+511)//SECTOR
        if (a+n-1)*SECTOR >= native.BYTES:
            raise ValueError("sector outside model")
        key = req.item,a,n
        tag = owner(req.item, first) if req.item in EXPERT else None
        trim = small and req.item in SMALL
        keep = pin and (req.item in FIXED or trim or tag in chosen)
        hit = keep and key in valid
        if hit:
            pieces = valid[key]
            if tag:
                expert_hits[req.stage].add(tag)
        elif keep:
            if req.stage != "prefill":
                raise ValueError("unfilled pin")
            pieces = pins[key] if req.item in FIXED else take(gaps, n, align, half)
        else:
            pieces = [(slots[j]+SECTOR, min(cap, n-j*cap)) for j in range((n+cap-1)//cap)]
        stats = scores[req.stage]
        stats.update(callbacks=1, raw=n*SECTOR, hit_B=n*SECTOR*int(hit),
                     expert_hit_B=n*SECTOR*int(hit and tag is not None),
                     fixed_hit_B=n*SECTOR*int(hit and req.item in FIXED),
                     small_hit_B=n*SECTOR*int(hit and trim))
        if not trim and (req.offset%SECTOR or req.size%SECTOR):
            stats["bounce_B"] += req.size
        ops = list(operations(req, pieces, hit, trim, cap))
        if len(ops)>63:
            raise ValueError("ring overflow")
        stats["max_ring"] = max(stats["max_ring"],len(ops) if not hit else 0)
        for sd,pi in ops:
            if sd:
                dat,dst,count,sector = sd
                if count != 512*((dat>>4)+1) or dat&15 != 5:
                    raise ValueError("descriptor length")
                for i in range(count//SECTOR):
                    block = dst//SECTOR+i
                    if keep and block in backing:
                        raise ValueError("double fill")
                    backing[block] = sector-LBA+i
                visits = count//16
                stats.update(sd_B=count, sd_jobs=1, shared_ACT=visits,
                             same_row_reACT=visits-rows_touched(dst,count))
            cart = pi[0]-0x10000000
            wanted = (req.offset if trim else a*SECTOR)+pi[1]
            for delta in range(-(cart%SECTOR), pi[2], SECTOR):
                if backing[(cart+delta)//SECTOR]*SECTOR != wanted+delta:
                    raise ValueError("stale or incorrect backing")
            stats.update(pi_B=pi[2], pi_jobs=1, pi_rows=rows_touched(cart,pi[2]))
        if check is not None:
            check(req, ops, trim, hit)
        if keep and not hit:
            # This update represents success after HEAD, error check and all PI joins.
            valid[key] = pieces
            bindings[key] = dict(item=req.item, file_sector=a, sectors=n, expert=tag,
                                 fill_ordinal=ordinal, fill=ops, hits=[])
        if export and hit:
            bindings[key]["hits"].append([req.stage, ordinal])
            if tag and not witness and len(ops)>2:
                witness = [bindings[key], ops]
        ordinal += 1
    if pin and any(k not in valid for k in pins):
        raise ValueError("unfilled fixed key")
    for phase,stats in scores.items():
        stats["expert_hits"] = len(expert_hits[phase])
        if stats["raw"] != stats["hit_B"] + stats["sd_B"]:
            raise ValueError("unattributed SD")
    summary = dict(phases=dict(scores), free_B=sum(n*SECTOR for _,n in gaps),
                   pins=len(valid), picked=sorted(chosen), example=witness)
    if export:
        summary["manifest"] = list(bindings.values())
    return summary


def study(schedule, manifest):
    result = {}
    for name,q,trim,aligned,pin in (("scratch",0,False,False,False),
                                     ("fixed",0,False,False,True),
                                     ("fixed_rounded",0,True,True,True),
                                     ("quota12",12,True,True,True),
                                     ("quota23_unaligned",23,True,False,True),
                                     ("quota23",23,True,True,True),
                                     ("halves",23,True,True,True),
                                     ("quota24_no_small",24,False,True,True)):
        result[name] = replay(schedule,manifest,q,trim,aligned,export=name=="halves",pin=pin,half=name=="halves")
    return result


def service(arms):
    """Price bytes at fixed rates only. No overlap credited to the schedule."""
    prices = {}
    for name,plan in arms.items():
        phases = plan["phases"]
        warm = sum((Counter(v) for k,v in phases.items() if k.startswith("decode")), Counter())
        warm["max_ring"] = max(v["max_ring"] for k,v in phases.items() if k.startswith("decode"))
        times = {}
        for stage,v in [*phases.items(), ("warm_total",warm)]:
            times[stage] = dict(sd_native_s=v["sd_B"]/18.042e6, sd_target_s=v["sd_B"]/20e6,
                                sd_long_s=v["sd_B"]/23.106e6, pi_s=v["pi_B"]/50.822e6,
                                sd_required_MBps=v["sd_B"]/1.2e6 if stage.startswith("decode") else None)
        n = sum(k.startswith("decode") for k in phases)
        prices[name] = dict(warm=dict(warm), service=times, decisions=n,
                            required_sd_MBps=warm["sd_B"]/n/1.2e6,
                            required_pi_MBps=warm["pi_B"]/n/1.2e6)
    fixed,now = prices["fixed"],prices["halves"]
    saved = fixed["warm"]["sd_B"]-now["warm"]["sd_B"]
    extra_cold = arms["halves"]["phases"]["prefill"]["sd_jobs"]-arms["fixed"]["phases"]["prefill"]["sd_jobs"]
    extra_pi = (now["warm"]["pi_jobs"]-fixed["warm"]["pi_jobs"]
                + arms["halves"]["phases"]["prefill"]["pi_jobs"]
                - arms["fixed"]["phases"]["prefill"]["pi_jobs"])
    return dict(arms=prices, saved_sd_B=saved, warm_service_saved_s=saved/18.042e6,
                incremental_cold_sd_jobs=extra_cold, incremental_all_pi_jobs=extra_pi,
                sensitivity_s=extra_cold*325e-6+extra_pi*25e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price", type=Path, help="price a completed scatter JSON")
    parser.add_argument("schedule", type=Path, nargs="?")
    parser.add_argument("manifest", type=Path, nargs="?")
    args = parser.parse_args()
    if args.price:
        print(json.dumps(service(json.loads(args.price.read_text())),indent=2))
        return
    if not args.schedule or not args.manifest:
        parser.error("supply SCHEDULE MAP or --price SCATTER")
    print(json.dumps(study(json.loads(args.schedule.read_text()),
                           json.loads(args.manifest.read_text())),indent=2))


if __name__ == "__main__":
    main()
