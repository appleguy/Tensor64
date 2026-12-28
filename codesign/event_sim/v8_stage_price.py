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


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.303
