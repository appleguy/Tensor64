#!/usr/bin/env python3
"""Capture exact VI framebuffer frames as PNG from Ares headless emulation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
import zlib

CACHE_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/ares-frame-grab")
ROOT = Path(__file__).resolve().parents[1]


def write_png(filename, width, height, rgba_data):
    """Write standard PNG from RGBA buffer with zero external dependencies."""
    line_bytes = width * 4
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0: None
        raw.extend(rgba_data[y * line_bytes:(y + 1) * line_bytes])
    compressed = zlib.compress(bytes(raw), level=6)

    def chunk(chunk_type, data):
        length = struct.pack(">I", len(data))
        c_type = chunk_type.encode("ascii")
        crc = struct.pack(">I", zlib.crc32(c_type + data) & 0xFFFFFFFF)
        return length + c_type + data + crc

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk("IHDR", ihdr) + chunk("IDAT", compressed) + chunk("IEND", b"")
    with open(filename, "wb") as f:
        f.write(png)


def get_binary(ares_root=None):
    """Compile or retrieve cached ares_frame_grab binary keyed by source hash."""
    if ares_root is None:
        ares_root = Path(os.environ.get("T64_DRYRUN_ARES_ROOT", "/Volumes/NVM/AI_Coding_Projects/third-party/ares"))
    ares = Path(ares_root).resolve()
    cpp_src = (ROOT / "scripts/ares_frame_grab.cpp").resolve()
    src_bytes = cpp_src.read_bytes()
    src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = CACHE_DIR / f"ares_frame_grab_{src_hash}"
    if bin_path.exists():
        return bin_path

    # Extract build flags from build_t64/build.ninja exactly as in ares_park_smoke.py
    lines = (ares / "build_t64/build.ninja").read_text().splitlines()

    def block(prefix):
        start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
        result = {}
        for line in lines[start + 1:]:
            if not line.startswith("  "):
                break
            key, _, value = line.strip().partition(" = ")
            result[key] = value
        return result

    obj = block("build ares/CMakeFiles/ares.dir/n64/rsp/rsp.cpp.o:")
    link = block("build desktop-ui/ares.app/Contents/MacOS/ares:")

    cmd = [
        "clang++", "-std=c++20", "-O3", "-mcpu=native", "-DNDEBUG", "-fwrapv",
        "-fno-strict-aliasing", "-fno-char8_t", "-Wno-deprecated-declarations",
        "-Wno-parentheses", "-DMIA_LIBRARY", "-I" + str(ares),
        *shlex.split(obj["DEFINES"]), *shlex.split(obj["INCLUDES"]),
        str(cpp_src),
        "nall/nall/CMakeFiles/nall.dir/nall.cpp.o",
        "nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o",
        *shlex.split(link["LINK_LIBRARIES"]), *shlex.split(link["LINK_PATH"]),
        "-Wl,-rpath," + str(ares / ".deps/ares-deps-macos-universal/lib"),
        "-Wl,-dead_strip", "-o", str(bin_path)
    ]

    print(f"Compiling ares_frame_grab ({src_hash})...", file=sys.stderr)
    subprocess.run(cmd, cwd=ares / "build_t64", check=True)
    return bin_path


def grab_frames(rom_path, frames, out_dir, max_frames=None, ares_root=None):
    """Run headless Ares and extract requested frames as PNG + JSON sidecar."""
    rom_path = Path(rom_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not max_frames:
        max_frames = max(frames) + 1 if frames else 1000

    bin_path = get_binary(ares_root)

    with tempfile.TemporaryDirectory(dir="/Volumes/NVM/AI_Agent_Runtime/tmp") as tmpdir:
        cmd = [str(bin_path), str(rom_path), tmpdir, str(max_frames)]
        for f in frames:
            cmd.append(str(f))

        subprocess.check_call(cmd)

        results = []
        for f in frames:
            meta_file = Path(tmpdir) / f"frame_{f:06d}.meta.json"
            rgba_file = Path(tmpdir) / f"frame_{f:06d}.rgba"
            rawfb_file = Path(tmpdir) / f"frame_{f:06d}.rawfb"

            if not meta_file.exists() or not rgba_file.exists():
                print(f"Warning: frame {f} not captured", file=sys.stderr)
                continue

            with open(meta_file) as jf:
                meta = json.load(jf)

            rawfb_data = rawfb_file.read_bytes() if rawfb_file.exists() else b""
            meta["raw_framebuffer_sha256"] = hashlib.sha256(rawfb_data).hexdigest()

            width = meta["render_width"]
            height = meta["render_height"]
            rgba_data = rgba_file.read_bytes()

            out_png = out_dir / f"frame_{f:06d}.png"
            out_json = out_dir / f"frame_{f:06d}.json"

            write_png(out_png, width, height, rgba_data)
            with open(out_json, "w") as jf:
                json.dump(meta, jf, indent=2)

            results.append((out_png, out_json))
            print(f"Wrote {out_png} ({width}x{height}) and {out_json}")

        return results


def main():
    p = argparse.ArgumentParser(description="Capture Ares VI framebuffer frames as PNG")
    p.add_argument("rom", type=Path, help="N64 ROM (.z64)")
    p.add_argument("--frames", type=str, default="64,256,864", help="Comma-separated frame indices (VI field events)")
    p.add_argument("--out", type=Path, default=Path("./ares_frames"), help="Output directory")
    p.add_argument("--max-frames", type=int, default=None, help="Maximum emulation frame count")
    p.add_argument("--ares", type=Path, default=None, help="Ares repository root")
    args = p.parse_args()

    frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    grab_frames(args.rom, frame_list, args.out, args.max_frames, args.ares)


if __name__ == "__main__":
    main()
