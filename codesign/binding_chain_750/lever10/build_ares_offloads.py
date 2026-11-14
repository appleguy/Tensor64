#!/usr/bin/env python3
"""Build only a lever10-local headless Ares RSP DMA adapter, pinned upstream.
Reads existing Ares ninja flags and archives, never edits Ares source tree.
"""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=Path("/Volumes/NVM/AI_Coding_Projects/third-party/ares")
BUILD=ROOT/"build_t64"
LINES=(BUILD/"build.ninja").read_text().splitlines()
def block(prefix):
    start=next(i for i,s in enumerate(LINES) if s.startswith(prefix))
    result={}
    for s in LINES[start+1:]:
        if not s.startswith("  "): break
        k,_,v=s.strip().partition(" = ")
        result[k]=v
    return result
obj=block("build ares/CMakeFiles/ares.dir/n64/rsp/rsp.cpp.o:")
link=block("build desktop-ui/ares.app/Contents/MacOS/ares:")
cmd=["clang++","-std=c++20","-O3","-mcpu=native","-fwrapv","-fno-strict-aliasing",
     "-fno-char8_t","-Wno-parentheses","-Wno-deprecated-declarations",
     "-dynamiclib","-Wl,-dead_strip"]
cmd+=shlex.split(obj["DEFINES"])+shlex.split(obj["INCLUDES"])
cmd += [str(HERE/"ares_offload_bridge.cpp"),"nall/nall/CMakeFiles/nall.dir/nall.cpp.o",
        "nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o"]
cmd += shlex.split(link["LINK_LIBRARIES"])+shlex.split(link["LINK_PATH"])
cmd += ["-Wl,-rpath,"+str(ROOT/".deps/ares-deps-macos-universal/lib"),
        "-o",str(HERE/"libares_offloads.dylib")]
result=subprocess.run(cmd,cwd=BUILD,capture_output=True,text=True)
(HERE/"ares-offloads-build.out").write_text(result.stdout)
(HERE/"ares-offloads-build.err").write_text(result.stderr)
if result.returncode: raise SystemExit(f"compiler exit {result.returncode}; see ares-offloads-build.err")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
receipt={"library_sha256":sha(HERE/"libares_offloads.dylib"),"bridge_sha256":sha(HERE/"ares_offload_bridge.cpp"),
         "ares_git_sha":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","--short=8","HEAD"],text=True).strip(),
         "upstream_rsp_source_sha256":sha(ROOT/"ares/n64/rsp/rsp.cpp"),
         "linked_ares_archive_sha256":sha(BUILD/"ares/libares.a"),
         "compiler_arguments":cmd}
(HERE/"ares-offloads-build-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("Ares adapter built",receipt["library_sha256"],"source",receipt["ares_git_sha"])
