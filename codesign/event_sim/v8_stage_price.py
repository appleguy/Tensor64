"""Matched physical SD requests including the cost of publishing a result to RDRAM."""
from statistics import median

from .v6_stream_price import C


def staging(r):
    if (r["mode"] != "native" or r["units"] != "Count" or r["end"]["cases"] != 24
            or r["extent"] != dict(file_sector=4896, lba=6888736, sectors=2048, ok=1)
            or len(r["cases"]) != 24 or len(r["pairs"]) != 12):
        raise ValueError("expected a complete, native read-only staging panel")
    shapes, metrics = {}, {}
    for group, n in enumerate((204, 158, 25)):
        rows = r["pairs"][group*4:group*4+4]
        parts = []
        for rep, pair in enumerate(rows):
            left = group*8 + rep*2
            a, b = r["cases"][left:left+2]
            d, s = (a,b) if rep in (0,3) else (b,a)
            if (d["arm"] != "d" or s["arm"] != "s" or
                    any((x["n"], x["off"], x["rep"], x["lba"], x["bytes"], x["check"]["ok"])
                        != (n, 256*rep, rep, 6888736+256*rep, 512*n, 1) for x in (d,s))
                    or pair != dict(n=n, off=256*rep, rep=rep, direct_id=d["id"], staged_id=s["id"],
                                    direct=d["total"], staged=s["total"], saved=d["total"]-s["total"])):
                raise ValueError("unmatched size, location, arm or timing")
            p = s["intervals"]
            if sum(p.values()) != s["total"] or min(p.values()) < 0:
                raise ValueError("stage attribution does not close")
            parts.append(p)
        savings = [x["saved"] for x in rows]
        measured = dict(direct_count=median(x["direct"] for x in rows),
                        staged_count=median(x["staged"] for x in rows),
                        saved_count=median(savings), min_count=min(savings), max_count=max(savings),
                        saved_ms=median(savings)/C, staged_wins=sum(t>0 for t in savings),
                        direct_first_ms=median(savings[::3])/C,
                        staged_first_ms=median(savings[1:3])/C,
                        pi_share=sum(p["pi_wait"] for p in parts)/sum(x["staged"] for x in rows))
        # Means, unlike separately computed medians, sum to the observed mean.
        means = {k: sum(x[k] for x in parts)/len(parts) for k in parts[0]}
        shapes[str(n)] = dict(pairs=rows, staged_intervals=parts, mean=means, **measured)
        metrics.update({f"s{n}_{k}":v for k,v in measured.items()})
        metrics.update({f"s{n}_mean_{k}":v for k,v in means.items()})
    return dict(metrics=metrics, shapes=shapes, extent=r["extent"], cal=r["cal"],
                scope="Four adjacent pairs per sector count, boot PI, one fixed test window. "
                      "Whole synchronous request including cache publication and PI completion. "
                      "No model or scalar inference in this run.")


def staging_fast(r):
    """Two mirrored triplets per size, including all profile transitions."""
    from scripts import tinybrain_staging_log as decoder

    if (r["mode"] != "native" or r["units"] != "Count" or r["terminal"] != decoder.FAST_END
            or r["boot"] != decoder.FAST_BOOT or r["image"]["mode"] != "image_c"
            or r["extent"] != decoder.EXTENT or r["cal"] != decoder.FAST_CAL
            or r["plan"] != decoder.FAST_PLAN or len(r["cases"]) != 90 or len(r["triplets"]) != 30):
        raise ValueError("expected complete matched FAST staging panel")
    shapes, metrics = {}, {}
    for group, n in enumerate(decoder.FAST_WIDTHS):
        triplets = r["triplets"][2*group:2*group+2]
        staged, fast = [], []
        for rep, triplet in enumerate(triplets):
            index = group*6 + rep*3
            cases = r["cases"][index:index+3]
            for j, x in enumerate(cases):
                if ((x["id"], x["arm"], x["n"], x["off"], x["rep"], x["lba"], x["bytes"],
                     x["check"]["ok"], x["total"]) !=
                    (index+j, decoder.FAST_ARMS[3*rep+j], n, 256*rep, rep, 6888736+256*rep,
                     512*n, 1, (x["end"]-x["start"]) & 0xffffffff)):
                    raise ValueError("unmatched triplet location, order or elapsed time")
                if x["arm"] == "d":
                    continue
                f = x.get("fast")
                if x["arm"] == "f" and (not f or f["restored"] != r["boot"]["boot"]
                        or f["off"] >> 16 != 0x5b00 or f["ok"] != 1):
                    raise ValueError("missing FAST handback")
                if decoder._partition(x, x["stage"], f) != x["intervals"]:
                    raise ValueError("inconsistent interval attribution")
                (fast if x["arm"] == "f" else staged).append(x["intervals"])
            if triplet != decoder._triplet(*cases):
                raise ValueError("triplet does not match raw clocks")
        fields = ("direct", "staged", "fast", "saved", "saved_fast", "staged_minus_fast")
        m = {k+"_count": median(t[k] for t in triplets) for k in fields}
        m.update(fast_wins=sum(t["saved_fast"] > 0 for t in triplets),
                 staged_wins=sum(t["saved"] > 0 for t in triplets),
                 pi_wait_saved_count=median(s["pi_wait"]-f["pi_wait"] for s,f in zip(staged, fast)),
                 profile_cost_count=median(f["fast_arm"]+f["fast_restore"] for f in fast))
        shapes[str(n)] = dict(triplets=triplets, staged_intervals=staged, fast_intervals=fast, **m)
        metrics.update({f"s{n}_{k}":v for k,v in m.items()})
    for term in ("direct", "staged", "fast", "saved", "saved_fast", "staged_minus_fast"):
        metrics[term+"_ms"] = sum(x[term] for x in r["triplets"])/C
    return dict(metrics=metrics, shapes=shapes, extent=r["extent"], cal=r["cal"], image=r["image"],
                scope="Two triplets per size. Offset 0 is d/s/f, 256 is f/s/d. Order and location "
                      "are confounded. Positive saved_fast is direct minus complete FAST wall. "
                      "Direct clocks include internal libcart profile changes. No model inference.")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.303 / .312
