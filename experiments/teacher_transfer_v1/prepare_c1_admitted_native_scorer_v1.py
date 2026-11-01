#!/usr/bin/env python3
"""Create-only Windows SCO-301 scorer with in-process native admission proof.

Compiles a distinct scorer source from an exact pinned existing Tensor64
stagea_score.cpp source. Does not modify the existing source or its build.
Preserves all legacy CPU scorer tests. The inserted GPU path refuses to load a
backend/model until the *same process* checks the fresh supervisor receipt,
current canonical lease, physical GPU UUID and driver-event disposition.

The source is a native Windows-specific companion to the approved WRX v8
SCO-301 admission helper, not a general Linux/Mac model runner.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA = "b570af2c298c79aca40da5d3aaac2db46fd10858df56876ed4ba57f388df0619"
SCHEMA = "tensor64-c1-posttrained-native-scorer-in-process-admission-v1"
INCLUDE_LINE = '#include "backend_init.hpp"'
ARGC_LINE = "if (argc != 9) {"
INIT_LINE = "    const auto requests = t64::read_requests(request_path);"
EXISTING_CLI = "usage: stagea_score MODEL.gguf REQUESTS.bin reference|candidate REF_LOGP.bin OUTPUT.jsonl THREADS GPU_LAYERS SPLIT_MODE"
NEW_CLI = ("usage: c1_posttrained_score_admitted MODEL.gguf REQUESTS.bin "
           "reference|candidate REF_LOGP.bin OUTPUT.jsonl THREADS GPU_LAYERS SPLIT_MODE "
           "[--admitted-receipt PATH --admitted-receipt-sha256 HEX]")
GATE = r"""
    // Strict in-process gate: caller is the native supervisor's DIRECT child.
    // A checked wrapper launching an unguarded C++ child is not accepted.
    if (gpu_layers > 0) {
        if (argc != 13 || std::string(argv[9]) != "--admitted-receipt"
            || std::string(argv[11]) != "--admitted-receipt-sha256") {
            throw std::runtime_error("GPU scorer requires exactly the pinned native admitted receipt");
        }
        t64_posttrained_admission::verify_or_throw(argv[10], argv[12]);
    } else if (argc != 9) {
        throw std::runtime_error("CPU fixture must not claim an admitted GPU receipt");
    }
"""

def sha(raw:bytes)->str:
    return hashlib.sha256(raw).hexdigest()

def build(source:Path,gate_header:Path,out:Path):
    if out.exists() or out.is_symlink():
        raise FileExistsError("create-only scorer source output")
    data=source.read_bytes()
    if sha(data)!=SOURCE_SHA:
        raise ValueError("source native scorer changed: explicit qualified rebase required")
    text=data.decode("utf-8")
    if (text.count(INCLUDE_LINE)!=1 or text.count(ARGC_LINE)!=1 or
        text.count(INIT_LINE)!=1 or text.count(EXISTING_CLI)!=1):
        raise ValueError("original native scorer insertion anchors changed")
    header=gate_header.read_bytes()
    if (b"PyRun_StringFlags" not in header or
        b"verify_cuda_gate" not in header or
        b"bd7b913c10bedbc" not in header):
        raise ValueError("in-process verification header not checked")
    text=text.replace(INCLUDE_LINE,
                      INCLUDE_LINE+'\n#include "c1_posttrained_admitted_launch_gate.hpp"',1)
    text=text.replace(ARGC_LINE,"if (argc != 9 && argc != 13) {",1)
    text=text.replace(EXISTING_CLI,NEW_CLI,1)
    text=text.replace(INIT_LINE,GATE+INIT_LINE,1)
    # No modifications to the underlying numerical scorer or output formats.
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(text,encoding="utf8")
    receipt={
        "schema":SCHEMA,
        "source_sha256":SOURCE_SHA,
        "in_process_gate_header_sha256":sha(header),
        "generated_scorer_sha256":sha(out.read_bytes()),
        "original_source_path":str(source),
        "generated_path":str(out),
        "cpu_support":True,
        "gpu_requires_supervisor_receipt":True,
        "gpu_model_loaded_before_receipt_verification":False,
        "requires_direct_child_of_native_supervisor":True,
        "original_native_logits_math_unchanged":True,
        "GPU_run_executed":False,
        "stop_rules":"never bypass exact WRX event disposition; revalidate present lease and 300-second receipt before backend/model load",
    }
    p=out.with_suffix(".receipt.json")
    with p.open("x") as f:json.dump(receipt,f,indent=2)
    if sha(out.read_bytes())!=receipt["generated_scorer_sha256"]:
        raise IOError("generated native source failed readback")
    print(json.dumps({"generated":str(out),"sha256":receipt["generated_scorer_sha256"],
         "header_sha256":receipt["in_process_gate_header_sha256"],
         "receipt_sha256":sha(p.read_bytes()),"gpu_used":False}))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--gate-header",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    build(a.source,a.gate_header,a.out)
