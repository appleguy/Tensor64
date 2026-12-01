#!/usr/bin/env python3
"""Resolve per-model generation EOS/tokenizer contracts from cached artifacts only.

Purpose: the SimpleStories V2 5M/11M smoke proved that a checkpoint's
generation_config.json can disagree with its tokenizer about EOS (config says id 2,
tokenizer says id 1 for '[EOS]', id 2 is '!'). Any trial harness that calls
model.generate() with defaults therefore silently truncates at punctuation.

This tool does not download anything and does not run models. It reads the cached
HF metadata for every arm in the SLM study and reports, per model:

  declared       eos_token_id from config.json / generation_config.json
  tokenizer_eos  eos token text + numeric id when tokenizer artifacts are cached
  status         OK | CONFLICT | UNVERIFIED

UNVERIFIED is the honest state for arms whose tokenizer files were never cached:
the harness must resolve the token id with the real tokenizer before any generation
run, and must never fall back to the config value silently.

Usage:
  python3 eos_contract.py [--work-root DIR] [--json OUT]
Exit code 0 always (report tool); 2 on bad arguments.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

DEFAULT_ROOT = "/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-slm-codesign-20261120"
# Extra local copies of tokenizer artifacts, keyed by HF repo, that were downloaded
# for the CPU smoke. Read-only; may not exist on a later host.
LOCAL_TOKENIZER_DIRS = {
    "SimpleStories/SimpleStories-V2-5M": "/tmp/t64-slm-simple-stories-v2-5m",
    "SimpleStories/SimpleStories-V2-11M": "/tmp/t64-slm-simple-stories-v2-11m",
}


def load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def special_token_ids(tokenizer_json_path):
    """Map special token text -> id from a HF tokenizer.json (added_tokens + vocab)."""
    j = load(tokenizer_json_path)
    if not j:
        return {}
    out = {}
    for a in j.get("added_tokens", []) or []:
        c = a.get("content")
        if c:
            out[c] = a.get("id")
    vocab = (j.get("model") or {}).get("vocab")
    if isinstance(vocab, dict):
        for k, v in vocab.items():
            out.setdefault(k, v)
    return out


def resolve(root, repo):
    slug = repo.replace("/", "__")
    meta = os.path.join(root, "public-metadata")
    cfg = load(os.path.join(meta, f"{slug}__config.json")) or {}
    gen = load(os.path.join(meta, f"{slug}__generation_config.json")) or {}

    declared = gen.get("eos_token_id", cfg.get("eos_token_id"))
    declared_bos = gen.get("bos_token_id", cfg.get("bos_token_id"))
    declared_pad = gen.get("pad_token_id", cfg.get("pad_token_id"))

    tokdir = LOCAL_TOKENIZER_DIRS.get(repo)
    text = None
    tok_id = None
    pad_text = None
    pad_id = None
    if tokdir and os.path.isdir(tokdir):
        ids = special_token_ids(os.path.join(tokdir, "tokenizer.json"))
        stm = load(os.path.join(tokdir, "special_tokens_map.json")) or {}
        text = stm.get("eos_token")
        pad_text = stm.get("pad_token")
        if text in ids:
            tok_id = ids[text]
        if pad_text in ids:
            pad_id = ids[pad_text]

    if tok_id is None:
        status = "UNVERIFIED"
    elif declared is None or int(declared) == int(tok_id):
        status = "OK"
    else:
        status = "CONFLICT"

    return {
        "repo": repo,
        "config_eos_token_id": cfg.get("eos_token_id"),
        "generation_eos_token_id": gen.get("eos_token_id"),
        "declared_eos_token_id": declared,
        "declared_bos_token_id": declared_bos,
        "declared_pad_token_id": declared_pad,
        "tokenizer_eos_text": text,
        "tokenizer_eos_id": tok_id,
        "tokenizer_pad_text": pad_text,
        "tokenizer_pad_id": pad_id,
        "status": status,
        "harness_rule": (
            "pass eos_token_id=<tokenizer id> explicitly, name the override in the receipt"
            if status != "UNVERIFIED"
            else "resolve tokenizer EOS with the real tokenizer before generation; "
            "never use the config value by default"
        ),
    }


def arms(root):
    specs = load(os.path.join(root, "MODEL_SPECS.json"))
    rows = specs if isinstance(specs, list) else (specs or {}).get("models", [])
    seen = []
    for m in rows:
        repo = m.get("repo") or m.get("hf_repo") or m.get("name")
        rev = m.get("revision") or m.get("sha") or ""
        if repo and "/" in str(repo):
            seen.append((repo, rev, m.get("name")))
    return seen


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=DEFAULT_ROOT)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    out = []
    for repo, rev, name in arms(a.work_root):
        r = resolve(a.work_root, repo)
        r["revision"] = rev
        r["arm"] = name
        out.append(r)

    conflicts = [r for r in out if r["status"] == "CONFLICT"]
    unverified = [r for r in out if r["status"] == "UNVERIFIED"]

    print(f"arms={len(out)} ok={sum(1 for r in out if r['status']=='OK')} "
          f"conflict={len(conflicts)} unverified={len(unverified)}")
    for r in out:
        flag = {"OK": "  ", "CONFLICT": "!!", "UNVERIFIED": "??"}[r["status"]]
        print(f"{flag} {r['status']:<10} {r['repo']:<46} declared={r['declared_eos_token_id']} "
              f"tokenizer={r['tokenizer_eos_text']!r}:{r['tokenizer_eos_id']}")

    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"report": "slm-eos-contract.v1", "arms": out,
                       "conflict_count": len(conflicts),
                       "unverified_count": len(unverified)}, fh, indent=1)
        print("wrote", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
