"""Two verified staged images and the paired gate/up schedule with native down."""
import os
from pathlib import Path
import subprocess
import sys
import build

MANIFEST="/mnt/d/t64/packed-v8-20261228/v8.json"
MANIFEST_HASH="4785dbec4e6304d7167af660e9e05bd61c2d4a1d81ec8975119ae2c4efc7b13d"
LOOKUP_GENERATOR="f9c66e4fd4ce51df11bacb986735121015685caf:benchmarks/n64/tinybrain/generate_v8_lookup.py"
LOOKUP_HASH="a252c6b17340ad5032a066a5769344b7724c0efa47ef9baab6a6352afc5955f0"
CHECKED_GENERATOR="fc175dfa164fc068297ec2cfa9e2a1f7d39a1aed:benchmarks/n64/tinybrain/generate_v8_lookup.py"
CHECKED_HASH="9a80fdb135ec144d6c8efa995948256b0884441e316d574d53456a131d4a5655"

def stream_hash(data):
    return subprocess.check_output(["zhash","-"],input=data).decode().split()[0]

def deployed_lookup(*, checked=False):
    """Keep the original control reproducible. New geometries use checked row fields."""
    # Both deployed baselines emit identical tables. Only the lookup and
    # embedding helper text changed. Require both original output digests.
    local = os.environ.get("T64_V8_LOOKUP")
    if local:
        header = verified(Path(local), LOOKUP_HASH)
        if checked:
            generator = subprocess.check_output(["git", "show", CHECKED_GENERATOR],
                                                cwd=build.N64, text=True)
            marker = "static int v8_lookup("
            helpers = generator.split(marker, 1)[1].split("#endif", 1)[0]
            header = header.split(marker, 1)[0] + marker + helpers + "#endif\n\n"
            if stream_hash(header.encode()) != CHECKED_HASH:
                raise ValueError("checked V8 lookup does not match deployed baseline")
        return header
    manifest=subprocess.check_output(["fleet-ssh","flux","cat",MANIFEST])
    if stream_hash(manifest)!=MANIFEST_HASH:
        raise ValueError("unexpected deployed V8 manifest: flux:"+MANIFEST)
    source, expected = (CHECKED_GENERATOR, CHECKED_HASH) if checked else (LOOKUP_GENERATOR, LOOKUP_HASH)
    generator=subprocess.check_output(["git","show",source],cwd=build.N64,text=True)
    header=subprocess.check_output([sys.executable,"-B","-c",generator],input=manifest)
    if stream_hash(header)!=expected:
        raise ValueError("generated lookup differs from the selected V8 header")
    return header.decode()

def verified(p, identity):
    if subprocess.check_output(["zhash",str(p)],text=True).split()[0]!=identity:
        raise ValueError(str(p))
    return p.read_text()

def configure():
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-mixed-20261228"
    build.NAME="tinybrain_staged_mixed"
    build.REF="18b26788945646a08957272f36c129132f2077f7"
    build.TRANSPORT="588cf7a21d703336515dde6b0e733244e3548367"
    build.CONTROLLER="420e0facaea2b86bcbe7e974080d40cab18143b6"
    build.EXTRA["v8_lookup_generated.h"]=deployed_lookup()
    plan=verified(build.N64.parents[2]/"lead/packed-executor-20261228/linked.inc",
        "2e1370b69c8bf6139ee543b67791677494e250043a4950e3e94954598b20efda")
    build.EXTRA["linked.inc"]=plan.replace('#include "v8_executor.h"','')

if __name__=="__main__":
    configure()
    {"build":lambda:build.build(mixed=True),"ares":lambda:build.ares("TBMG")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
