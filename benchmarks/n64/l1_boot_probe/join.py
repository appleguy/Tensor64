"""Compose the N64 executable and two safe V3 extents. Run inside a sealed stage."""
import argparse
import hashlib
import json
from pathlib import Path
from l1_sc64 import Media


def sha(data):
    return hashlib.sha256(data).hexdigest()


def join(program, payload, manifest):
    doc = json.loads(manifest)
    spec = doc["image"]
    media = Media(spec["pivot"], spec["logical_bytes"])
    if spec != media.describe() or sha(payload) != doc["capsule"]:
        raise ValueError("wrong media layout or payload")
    if sha(manifest).encode() not in program or sha(payload).encode() not in program:
        raise ValueError("program was built with another manifest")
    rom = media.package(program, payload)
    if media.extract(rom) != payload or rom[:len(program)] != program:
        raise ValueError("round trip")
    return rom


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("program", type=Path)
    p.add_argument("rom", type=Path)
    a = p.parse_args()
    program = a.program.read_bytes()
    payload = Path("capsule.bin").read_bytes()
    manifest = Path("manifest.json").read_bytes()
    rom = join(program, payload, manifest)
    with a.rom.open("xb") as f:
        f.write(rom)
    print(json.dumps(dict(sha256=sha(rom), size=len(rom), exe=sha(program), exe_bytes=len(program),
                          capsule=sha(payload), manifest=sha(manifest))))
