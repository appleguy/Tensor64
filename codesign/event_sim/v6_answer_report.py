"""Standalone drill-down for the scored physical answer pair."""
from html import escape
from itertools import zip_longest

from .v6_stream_price import HZ
from .v6_answer_price import STOP


def piece(value):
    return escape(repr(bytes.fromhex(value).decode("utf-8", "backslashreplace")))


def bar(label, elapsed, read, maximum):
    return (f'<div class="bar"><b>{label}</b><div class="track">'
            f'<span style="width:{100*read/maximum:.5f}%"></span>'
            f'<i style="width:{100*(elapsed-read)/maximum:.5f}%"></i></div>'
            f'<b>{elapsed:.4f} s</b></div>')


def render(pair):
    runs = {"Stock": pair["stock"], "FAST": pair["fast"]}
    out = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V6 · b18 prediction clocks</title>
<style>
body{margin:2rem auto;max-width:860px;padding:0 1rem;font:16px/1.5 system-ui;color:#152d3c;background:#f6f8fa}
b,td{font-variant-numeric:tabular-nums}p,code{overflow-wrap:anywhere}
h1{line-height:1.1}h2{font-size:1.1rem;margin-top:2rem}
details{background:white;border:1px solid #cad8df;border-radius:12px;padding:.9rem;margin:.8rem 0}
summary{font-weight:650;cursor:pointer}section{font-size:.91rem}
.bar{display:grid;grid-template-columns:3.5rem auto 6.8rem;align-items:center;gap:.4rem;margin:.6rem 0}
.bar b:last-child{text-align:right}.track{height:16px;display:flex;background:#e7ebef}
span,.read{background:#006960}i,.other{background:#344e85}
.read,.other{color:white;padding:3px 6px;font-weight:600;border-radius:4px}
footer{margin:2rem 0;font-size:.78rem;color:#466078;overflow-wrap:anywhere}
table{border-collapse:collapse;width:100%;font-size:.88rem}
td,th{text-align:right;padding:5px 2px;border-bottom:1px solid #e1e6ed}
td:first-child,th:first-child{text-align:left}
</style><main><b>TENSOR64 &nbsp; / &nbsp; V6 THINK · V8 &nbsp; / &nbsp; b18</b>
<h1>From 23 prompt IDs to the last decision</h1>
<p><b class="read">Read calls</b> include SD, PI and CPU work inside the callback.
<b class="other">Other time</b> is everything outside those calls. The clocks cannot
separate SD busy time, PI wait, cache misses or arithmetic within a bracket.</p>
<h2>Whole run · mount through cleanup</h2>"""]
    peak = max(r["metrics"]["total_s"] for r in runs.values())
    for label, run in runs.items():
        m = run["metrics"]
        out.append(bar(label, m["total_s"], m["read_s"], peak))
        out.append(f'<section>{piece(run["answer_hex"])} · {run["reason"]} · {len(run["ids"])} predictions'
                   f' · {m["read_calls"]:,} reads · {m["read_bytes"]:,} B · {m["read_s"]:.4f} s inside reads'
                   f' · {m["outside_read_s"]:.4f} s outside</section>')
    if pair["matched_fast_path"]:
        out.append(f'<p>Stock minus FAST <b>{pair["metrics"]["total_saved_s"]:+.4f} s</b> '
                   f'on matching IDs and pieces. One run per arm.</p>')
    else:
        out.append("<p>Whole-run speed comparison unavailable. Check answer agreement and FAST use.</p>")
    out.append('<details><summary>Setup, rendering and cleanup</summary>'
               '<table><tr><th>Seconds</th><th>Stock</th><th>FAST</th></tr>')
    for key in ("mount_seconds", "init_seconds", "piece_seconds", "cleanup_seconds", "unassigned_s"):
        out.append("<tr><td>"+key.split("_")[0].title()+"</td>"+
                   "".join(f'<td>{r["metrics"][key]:.7f}</td>' for r in runs.values())+"</tr>")
    out.append("</table><p>Piece times are included once in the whole run. Formatting and USB output follow cleanup. "
               "Cold arrival ranges assign none or all of the uninstrumented gaps before each ID.</p></details>")
    out.append("<h2>Decisions · expand each for read and piece detail</h2>"
               "<p>Each pair has its own scale. Decision bars exclude rendering. Select a row to compare bytes and waits.</p>")
    for i, (a,b) in enumerate(zip_longest(*(r["choices"] for r in runs.values()))):
        rows = [(label, row) for label, row in zip(runs, (a,b)) if row]
        top = max(r["decision"]["seconds"] for _, r in rows)
        name = "Prefill" if i == 0 else f"Decode {i}"
        ids = " / ".join(str(r["token"]) for _,r in rows)
        delta = pair["decisions"][i]["decision"] if a and b else None
        change = f'{delta["ticks"]/HZ:+.4f} s' if delta else "unmatched history"
        out.append(f'<details open><summary>{name} · IDs {ids} · {change}</summary>')
        for label, row in rows:
            d, p = row["decision"], row["piece"]
            lo, hi = row["from_mount_to_id_s"]
            text = "STOP" if row["token"] in STOP else piece(row["output_hex"])
            out.append(bar(label, d["seconds"], d["read_seconds"], top))
            out.append(f'<section>{text} · {d["calls"]:,} calls · {d["bytes"]:,} B · '
                       f'{d["read_seconds"]:.5f} s in reads · {d["other_seconds"]:.5f} s outside<br>'
                       f'Mount to ID {lo:.7f}–{hi:.7f} s · rendering {p["ticks"]:,} Count</section>')
        out.append("</details>")
    cal = pair.get("calibration", {})
    if cal.get("eligible"):
        out.append('<h2>Model reads only · measured minus projected seconds</h2>'
                   '<p>Projection uses an earlier SD window. Mount and cleanup are excluded.</p>'
                   '<table><tr><th>Phase</th><th>Stock</th><th>FAST</th></tr>')
        for key in cal["stock"]:
            out.append("<tr><td>"+escape(key)+"</td>"+"".join(
                f'<td>{cal[k][key]["residual_s"]:+.6f}</td>' for k in ("stock","fast"))+"</tr>")
        out.append("</table>")
    out.append("<footer>tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · "
               "trial-dlq.12.45.24.282</footer></main></html>")
    return "\n".join(out)
