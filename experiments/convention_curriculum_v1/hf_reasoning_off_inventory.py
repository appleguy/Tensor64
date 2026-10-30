#!/usr/bin/env python3
"""Offline inventory of cached models supporting an explicit reasoning-off mode.

Reads only local HF snapshot metadata and GGUF headers. NEVER reads weight
tensors, downloads, imports an inference framework, or launches a model.

An explicit chat-template switch is evidence that the model can be *prompted*
in direct-answer mode, not proof that the current runtime honors the switch.
Documented-family entries are weaker, require native-template/runtime checks.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
from datetime import datetime, timezone


def safe_read(path: pathlib.Path, limit=800_000):
    try:
        if path.is_file():
            with path.open("rb") as f:
                return f.read(limit).decode("utf-8", "replace")
    except (OSError, UnicodeError):
        pass
    return ""


def collect_text_metadata(folder):
    parts = []
    names = ["chat_template.jinja", "chat_template.txt", "tokenizer_config.json",
             "config.json", "README.md", "generation_config.json"]
    found = []
    for name in names:
        p = folder / name
        if not p.is_file():
            continue
        val = safe_read(p)
        if not val:
            continue
        found.append(name)
        if name.endswith(".json"):
            try:
                doc = json.loads(val)
                if name == "tokenizer_config.json":
                    template = doc.get("chat_template", "")
                    parts.append(json.dumps(template)[:400_000])
                if name == "config.json":
                    parts.append(json.dumps({"model_type": doc.get("model_type"),
                                             "architectures": doc.get("architectures")}))
            except (ValueError, TypeError):
                pass
        elif name == "README.md":
            # Model cards are descriptions, not a locally executable chat template.
            # Never upgrade a model to template-verified based on README examples.
            pass
        else:
            parts.append(val[:400_000])
    return "\n".join(parts), found


# GGUF 3 metadata encoding; skip arrays and weight tensor tables entirely.
class GGUFHeader:
    def __init__(self, path):
        self.path = path
        self.f = None

    def read(self, n):
        result = self.f.read(n)
        if len(result) != n:
            raise ValueError("truncated GGUF header")
        return result

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def text(self, keep=False):
        n = self.u64()
        if n > 10_000_000:
            raise ValueError("oversized string metadata")
        if keep:
            return self.read(n).decode("utf-8", "replace")
        self.f.seek(n, 1)
        return ""

    def value(self, kind, keep=False):
        widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4,
                  6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind in widths:
            data = self.read(widths[kind])
            if keep and kind in (4, 10):
                return struct.unpack("<I" if kind == 4 else "<Q", data)[0]
            return None
        if kind == 8:
            return self.text(keep)
        if kind == 9:
            element_type = self.u32()
            count = self.u64()
            if count > 10_000_000:
                raise ValueError("oversized GGUF metadata array")
            if element_type in widths:
                self.f.seek(widths[element_type] * count, 1)
            elif element_type == 8:
                for _ in range(count):
                    self.text(False)
            else:
                for _ in range(count):
                    self.value(element_type, False)
            return None
        raise ValueError(f"unsupported GGUF metadata type {kind}")

    def scan(self):
        result = {}
        with self.path.open("rb") as self.f:
            if self.read(4) != b"GGUF":
                raise ValueError("invalid GGUF magic")
            version = self.u32()
            if version not in (2, 3):
                raise ValueError(f"unsupported GGUF version {version}")
            self.u64()  # tensor count, not loaded
            kv_count = self.u64()
            if kv_count > 20_000:
                raise ValueError("unexpected GGUF metadata key count")
            for _ in range(kv_count):
                key = self.text(True)
                kind = self.u32()
                want = ("chat_template" in key or key in
                        ("general.name", "general.basename", "general.architecture",
                         "tokenizer.ggml.model", "split.count", "split.no"))
                value = self.value(kind, keep=want)
                if want:
                    result[key] = value
        return result


def decide(name, content, files):
    low = name.lower()
    if re.search(r"(^|[-_/\.])base([-/_.]|$)", low):
        return "base_not_candidate", "Base checkpoint, excluded from instruction-teacher selection"
    if any(x in low for x in ("clip-vit", "pe-core", "vision-encoder", "timm--", "whisper-")):
        return "not_text_teacher", "Not a text-generation instruction teacher"
    # An explicit vendor-documented reasoning-only checkpoint must not be
    # reclassified as switchable merely because a quant's template is modified.
    if "lfm2.5-24b-a2b" in low or "lfm2.5-8b-a1b" in low:
        return "reasoning_only", "Reasoning-only LFM2.5 post-training; no publisher-supported off mode"
    # Stronger evidence requires actual template syntax, not model-card prose.
    template = content
    has_switch = bool(re.search(r"enable_thinking", template, re.I))
    template_file = any("chat_template" in s for s in files) or "tokenizer_config.json" in files
    branch = bool(re.search(r"enable_thinking.{0,100}(\bis false\b|==\s*false|==\s*False|not\s+enable_thinking)|(?:if\s+not\s+enable_thinking)", template, re.I | re.S))
    if template_file and has_switch and branch:
        return "switch_in_local_template", "Locally cached template has an enable_thinking false branch; runtime still must be checked"
    if any(s in low for s in ("qwen3.8", "qwen3.5", "nemotron-3.5")):
        return "switch_documented_family", "Vendor documents enable_thinking=false for this post-trained family; specific local artifact not verified"
    if has_switch:
        return "switch_mentioned_unverified", "Mentions thinking switch but no verified template false branch"
    return "unknown", "No explicit reasoning-off evidence in cached local metadata"


def hf_inventory(cache):
    results = []
    if not cache.is_dir():
        return results
    for repo in sorted(cache.glob("models--*")):
        if not repo.is_dir():
            continue
        repo_id = repo.name[8:].replace("--", "/")
        revs = repo / "snapshots"
        if not revs.is_dir():
            results.append(dict(name=repo_id, origin="hf-cache", cache=str(cache),
                                revision=None, metadata=[], artifact_state="no snapshots",
                                classification="unknown", reason="Repo directory without snapshot"))
            continue
        for snap in sorted(revs.iterdir()):
            if not snap.is_dir():
                continue
            text, metadata = collect_text_metadata(snap)
            names = [x.name for x in snap.iterdir() if x.is_file()]
            weights = [x for x in names if x.endswith((".safetensors", ".gguf", ".bin", ".pt"))]
            cls, reason = decide(repo_id, text, metadata)
            results.append(dict(name=repo_id, origin="hf-cache", cache=str(cache),
                                revision=snap.name, metadata=metadata,
                                artifact_state=("weights_present" if weights else "metadata_only_or_partial"),
                                classification=cls, reason=reason))
    return results


def local_ggufs(root):
    results = []
    if not root.is_dir():
        return results
    groups = {}
    for p in root.rglob("*.gguf"):
        if not p.is_file():
            continue
        # All split shards of one model share one identity, only inspect part 1.
        basename = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", p.name, flags=re.I)
        key = (str(p.parent), basename)
        groups.setdefault(key, []).append(p)
    for (folder, name), parts in sorted(groups.items()):
        parts.sort(key=lambda p: p.name)
        path = parts[0]
        meta = {}
        error = None
        try:
            meta = GGUFHeader(path).scan()
        except (OSError, ValueError, struct.error) as exc:
            error = f"{type(exc).__name__}: {exc}"
        template = "\n".join(str(v) for k, v in meta.items() if "chat_template" in k)
        fns = ["GGUF:tokenizer.chat_template"] if template else []
        cls, reason = decide(str(path.parent) + "/" + name + " " +
                             str(meta.get("general.name") or ""), template, fns)
        results.append(dict(name=name, origin="local-gguf", directory=folder,
                            shards=len(parts), total_bytes=sum(p.stat().st_size for p in parts),
                            header_model_name=meta.get("general.name"),
                            artifact_state=("header_ok" if not error else "header_error"),
                            metadata=fns, classification=cls,
                            reason=reason, header_error=error))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", action="append", default=[], help="HF hub cache root; repeatable")
    cli.add_argument("--gguf-root", action="append", default=[], help="Local model folder; GGUF headers only")
    cli.add_argument("--only-off", action="store_true", help="Print only explicit or vendor-documented switches")
    cli.add_argument("--json-out", type=pathlib.Path, help="Save machine-readable, local metadata-only report")
    args = cli.parse_args()
    rows = []
    for p in args.cache:
        rows.extend(hf_inventory(pathlib.Path(p).expanduser()))
    for p in args.gguf_root:
        rows.extend(local_ggufs(pathlib.Path(p).expanduser()))
    result = dict(schema="t64-local-reasoning-capability-inventory-v1",
                  generated_utc=datetime.now(timezone.utc).isoformat(),
                  disclaimer="Offline metadata inference, not tested inference or guaranteed quant fidelity",
                  scanned_cache_roots=args.cache, scanned_gguf_roots=args.gguf_root,
                  counts={k:sum(x["classification"] == k for x in rows)
                          for k in sorted(set(x["classification"] for x in rows))},
                  results=rows)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    printed = [r for r in rows if not args.only_off or r["classification"] in
               ("switch_in_local_template", "switch_documented_family")]
    print("OFFLINE LOCAL MODEL INVENTORY", len(rows), "models/revisions; selected", len(printed))
    print("COUNTS", json.dumps(result["counts"], sort_keys=True))
    for row in printed:
        print(f'{row["classification"]:27} {row["origin"]:11} '
              f'{row["name"][:71]:71} {row["artifact_state"]}')
    if args.json_out:
        print("REPORT", args.json_out)


if __name__ == "__main__":
    main()
