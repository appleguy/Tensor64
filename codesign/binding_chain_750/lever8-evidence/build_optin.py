#!/usr/bin/env python3
"""Build a guarded evidence ROM without changing the canonical source or builder.

Without --g3-tick-evidence, invokes the canonical builder with exactly the
caller arguments. On: source templates are patched only in memory, with strict
anchor validation, and artifacts must remain below this lane.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
BUILDER=ROOT/"scripts/build_g3_stream_decoder_v1.py"
SOURCE=ROOT/"benchmarks/n64/heldout_x5_v6/x5v6_main.c"
TEMPLATES={
    ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h": "patch_header",
    ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h": "patch_attention",
    ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h": "patch_ffn",
    ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h": "patch_tile",
}
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE))
import stage_evidence as stage

CLASSES=("poll","isr","submit","sync","flush","softmax","reduce","wait","q6","cache")
def select_classes(argv: list[str], enabled: bool) -> tuple[list[str],int,bool,str]:
    selectors=[a for a in argv if a.startswith("--g3-evidence-classes=")]
    if len(selectors)>1: raise SystemExit("duplicate --g3-evidence-classes")
    if selectors and not enabled: raise SystemExit("class selection requires --g3-tick-evidence")
    label=selectors[0].split("=",1)[1] if selectors else "route"
    if label=="route": mask,route=0,True
    else:
        names=label.split(",")
        if (not 1<=len(names)<=2 or len(names)!=len(set(names)) or
                any(x not in CLASSES for x in names)):
            raise SystemExit("choose route or one/two classes from "+",".join(CLASSES))
        mask=sum(1<<CLASSES.index(x) for x in names)
        route=False
    return [a for a in argv if a not in selectors],mask,route,label


def main():
    enabled="--g3-tick-evidence" in sys.argv[1:]
    args,class_mask,route,selected=select_classes([x for x in sys.argv[1:] if x!="--g3-tick-evidence"],enabled)
    if args.count("--output-root")!=1 or args.index("--output-root")+1>=len(args):
        raise SystemExit("exactly one --output-root required")
    out=Path(args[args.index("--output-root")+1]).resolve()
    if not out.is_relative_to(HERE):
        raise SystemExit("output-root must be under lever8-evidence")
    if enabled:
        required={"--g3-sustained","--g3-physical","--g3-t75"}
        if not required.issubset(args):
            raise SystemExit("evidence requires guarded sustained physical T75")
        if any(x.startswith(("--g3-edge-","--g3-resource-","--g3-rsp-group-",
                              "--g3-attn-chunk-","--g3-pi-cause-")) for x in args):
            raise SystemExit("evidence owns the edge probe; cannot combine modes")
        args += ["--g3-edge-trace","--g3-edge-ring-probe"]
    counts={"main":0, "generated_main":0, **{f.stem:0 for f in TEMPLATES}}
    hashes={}
    old_read_text,old_read_bytes,old_write_bytes=Path.read_text,Path.read_bytes,Path.write_bytes
    from scripts import build_heldout_x5_v6 as upstream
    old_strip=upstream.strip_router_defer_optin

    def preserve_inactive_router(s):
        # G3 drops this branch before edge-ring staging, but the shared
        # stager checks both anchors. A dead #if 0 stub restores the anchor.
        stripped=old_strip(s)
        anchor="    if (tok >= E_CTX || !stream.route_ready[tok]) return false;"
        if stripped.count(anchor)!=1:
            raise ValueError("router stub anchor drift")
        return stripped.replace(anchor,
            "#if 0 /* diagnostic-only original disabled router branch */\n"
            "    if (tok >= E_CTX || !route_known(tok, load_group(k) * 2 + l)) return false;\n"
            "#endif\n"+anchor,1)

    def read_text(p,*a,**kw):
        raw=old_read_text(p,*a,**kw)
        if enabled and p==SOURCE:
            patched=stage.patch_main(raw)
            counts["main"]+=1
            hashes["main"]=hashlib.sha256(patched.encode()).hexdigest()
            return patched
        return raw

    def read_bytes(p,*a,**kw):
        raw=old_read_bytes(p,*a,**kw)
        if enabled and p in TEMPLATES:
            method=TEMPLATES[p]
            patched=(stage.patch_header(raw,class_mask=class_mask,route=route)
                     if method=="patch_header" else getattr(stage,method)(raw))
            counts[p.stem]+=1
            hashes[p.stem]=hashlib.sha256(patched).hexdigest()
            return patched
        return raw

    def write_bytes(p, blob, *a, **kw):
        if (enabled and p.name=="main.c" and p.parent.name=="e2e_decoder_v1"
                and out in p.parents and b"        uint32_t t0=TICKS_READ();" in blob):
            patched=stage.patch_generated_main(blob)
            counts["generated_main"]+=1
            hashes["generated_main"]=hashlib.sha256(patched).hexdigest()
            return old_write_bytes(p, patched, *a, **kw)
        return old_write_bytes(p, blob, *a, **kw)

    try:
        if enabled:
            Path.write_bytes=write_bytes
            Path.read_text=read_text
            Path.read_bytes=read_bytes
            upstream.strip_router_defer_optin=preserve_inactive_router
        sys.argv=[str(BUILDER),*args]
        runpy.run_path(str(BUILDER),run_name="__main__")
    finally:
        Path.read_text,Path.read_bytes,Path.write_bytes=old_read_text,old_read_bytes,old_write_bytes
        upstream.strip_router_defer_optin=old_strip
    if enabled and (not counts["main"] or counts["generated_main"]!=1 or any(not counts[f.stem] for f in TEMPLATES)):
        raise RuntimeError("evidence build failed to stage all required sources")
    out.mkdir(parents=True,exist_ok=True)
    (out/"tick-evidence-build.json").write_text(json.dumps({
        "schema":"g3-tick-evidence-build-v2","enabled":enabled,
        "detail_mode":"route" if route else "cpu", "class_mask":class_mask, "selected_classes":selected,
        "builder_sha256":hashlib.sha256(old_read_bytes(BUILDER)).hexdigest(),
        "source_sha256":hashlib.sha256(old_read_bytes(SOURCE)).hexdigest(),
        "stager_sha256":hashlib.sha256(old_read_bytes(Path(stage.__file__))).hexdigest(),
        "header_sha256":hashlib.sha256(old_read_bytes(HERE/"tick_evidence.h")).hexdigest(),
        "counts":counts,"staged_sha256":hashes,
        "hardware":"not accessed",
        "limitation":"CPU-only timing + PI software edges; no guest-side RSP or physical SP DMA edges",
    },indent=2,sort_keys=True)+"\n")
    print("TICK_EVIDENCE_BUILD",json.dumps({"on":enabled,"class_mask":class_mask,"detail_mode":selected,"counts":counts,"sha256":hashes},sort_keys=True))

if __name__=="__main__":
    main()
