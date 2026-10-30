#!/usr/bin/env python3
"""Build the sanitized action-coverage document for SCO-226 attempts 1 and 2 from the extracted
rollout turn files in sco127/seat/evidence (read-only; prints no window text)."""
import hashlib
import json
import os
import re

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seat")
ATT = "/Volumes/NVM/AI_Agent_Runtime/state/z-agent/runners/attempts/"
TEXT_ENTRY = re.compile(r"app\.(?:type\w*|insertText\w*|setValue\w*|paste\w*)")
RETURN_KEY = re.compile(r"pressKey\(['\"](?:Return|Enter)")
KEY_NAMES = re.compile(r"pressKey\(['\"]([^'\"]+)")
ERR = re.compile(r"(The user changed '[^']*'|The browser access host is unavailable|keyNotFound[^\"\\]{0,60})")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ev = os.path.join(BASE, "evidence")
    out = [
        "# Managed seat turn evidence for SCO-226 attempts 1 and 2 (HOST, read-only extraction, UNCLEAN)\n",
        "Source: the seat's own Codex rollout on the M2, "
        "`/Users/scott/.codex/sessions/2026/10/27/rollout-2026-10-27T19-38-37-01a1805f-b109-7750-a8dd-995b29f7a6b2.jsonl` "
        "(thread `01a1805f-b109-7750-a8dd-995b29f7a6b2`). Extracted by ordinal range with `sed`; the copies are in the private "
        "folder `sco127/seat/evidence/` (mode 700) because the accessibility text in them shows the owner's other Chrome windows. "
        "This file lists only API calls, titles and outcomes, not window text.\n",
    ]
    spec = [
        ("attempt1-turn-01a1898d", "Attempt 1", "paperclip-44de82e45c19ead743699340/attempt-000001.json",
         "042b44cb9106da666ee0564f5e3f34a400fec96c4b61ec57019131517b66279e",
         "126f710f-0691-458e-9502-3a9bc39a9aff (ChatGPT Web agent, 21:25:18Z-21:27:29Z, exit 1 on a daemon status timeout). Run "
         "c8bc2ad7-de27-47a6-a302-c3b86086a8ff (21:50:22Z-22:30:22Z, exit 1) was a continuation that re-inspected the closed attempt on old code and did not contact the seat"),
        ("attempt2-turn-01a189d1", "Attempt 2", "paperclip-44de82e45c19ead743699340/attempt-000002.json",
         "c8436a3d2772b8b8fe0c4656d445db147157e32b187cc67ff479fa06c626e600",
         "500b77e4-d0b6-4e49-8817-5cb667f49629 (ChatGPT Web agent, 22:38:56Z-22:40:38Z, exit 1; recovery action 296481c8-a8a3-43b1-a94d-636e1ff2810e)"),
    ]
    for name, label, rec, board_hash, run in spec:
        rows = [json.loads(line) for line in open(os.path.join(ev, name + ".jsonl"))]
        started = next(r for r in rows if r["payload"].get("type") == "task_started")
        done = next(r for r in rows if r["payload"].get("type") == "task_complete")
        rec_hash = sha(ATT + rec)
        verdict = "match" if rec_hash == board_hash else "DIFFERENT"
        final = (done["payload"].get("last_agent_message") or "").strip()
        out.append(
            f"\n## {label}\n"
            f"- Turn id `{started['payload'].get('turn_id')}`; rollout ordinals {rows[0]['ordinal']}-{rows[-1]['ordinal']} "
            f"({len(rows)} lines); started {started['timestamp']}, completed {done['timestamp']}.\n"
            f"- Terminal run identity: {run}.\n"
            f"- Evidence file sha256 `{sha(os.path.join(ev, name + '.jsonl'))}`.\n"
            f"- Attempt record `{rec}`, current sha256 `{rec_hash}` (Board hash `{board_hash}`: {verdict}).\n"
            f"- Seat final statement: {json.dumps(final)}\n\n"
            "| # | ordinal | time (UTC) | call | title | outcome |\n|---|---|---|---|---|---|"
        )
        calls, outs = {}, {}
        for r in rows:
            p = r["payload"]
            if r["type"] == "response_item" and p.get("type") == "function_call":
                try:
                    a = json.loads(p["arguments"])
                except Exception:
                    a = {}
                code = re.sub(r"\s+", " ", a.get("code", "") or "")[:140]
                if p.get("name") != "js":  # e.g. js_reset: the kernel reset, no UI input
                    code = "[" + p.get("name", "?") + " " + json.dumps(a) + "]"
                calls[p["call_id"]] = (r["ordinal"], r["timestamp"][11:23], a.get("title") or "", code)
            if r["type"] == "response_item" and p.get("type") == "function_call_output":
                o = p.get("output")
                outs[p["call_id"]] = o if isinstance(o, str) else json.dumps(o)
        ordered = sorted(calls.items(), key=lambda kv: kv[1][0])
        for i, (cid, c) in enumerate(ordered, 1):
            m = ERR.search(outs.get(cid, ""))
            out.append(f"| {i} | {c[0]} | {c[1]} | `{c[3].replace('|', '/')}` | {c[2]} | {m.group(1) if m else 'ok'} |")
        codes = "\n".join(c[3] for _, c in ordered)
        names = {}
        for r in rows:
            if r["type"] == "response_item" and r["payload"].get("type") == "function_call":
                key = r["payload"].get("namespace", "") + "/" + r["payload"].get("name", "")
                names[key] = names.get(key, 0) + 1
        kinds = {}
        for r in rows:
            if r["type"] == "response_item" and r["payload"].get("type") not in (None, "function_call", "function_call_output", "reasoning"):
                kinds[r["payload"]["type"]] = kinds.get(r["payload"]["type"], 0) + 1
        out.append(f"\nEvery model tool call in this turn, by tool: {json.dumps(names, sort_keys=True)}. Other response items: {json.dumps(kinds, sort_keys=True)}. "
                   "There is no shell, file or web-search tool call; every action ran inside the cua_repl `js` tool (in attempt 2 two of those calls used the browser-access-host API and failed).")
        out.append(
            f"\nTool calls: {len(ordered)}. Text-entry calls (`type*`, `insertText`, `setValue`, `paste`): "
            f"{len(TEXT_ENTRY.findall(codes))}. Return/Enter key presses: {len(RETURN_KEY.findall(codes))}. "
            f"Keys pressed: {sorted(set(KEY_NAMES.findall(codes)))}.\n"
        )
    diag = os.path.join(ev, "after-attempt2-diagnostics-00Z.jsonl")
    out.append(
        "\n## After attempt 2 (not part of SCO-226)\n"
        "Two read-only diagnostic turns were sent to the seat by someone else: 00:02:40Z (`cua.getState()`, browser host unavailable) "
        "and 00:09:58Z (`app.getAXState`, worked and returned the owner's front Chrome window; its output shows titles of unrelated "
        f"personal tabs). Evidence sha256 `{sha(diag)}`. Nothing was typed in either. Each read of the shared Chrome puts the owner's "
        "window text into the seat's rollout log on the M2.\n"
    )
    with open(os.path.join(BASE, "ATTEMPT-EVIDENCE-SCO226.md"), "w") as fh:
        fh.write("\n".join(out))


if __name__ == "__main__":
    main()
