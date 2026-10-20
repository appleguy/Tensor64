#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
if [[ -z "${N64_INST:-}" ]]; then
  echo "Set N64_INST to the native libdragon installation prefix." >&2
  exit 2
fi

cd "$ROOT"
scripts/check_upstream_main_only.sh
make -C "$HERE" clean all
PI_LAYOUT=$(python3 - "$HERE" "$HERE/t64_probe_rom2.z64" <<'PY'
import sys
from pathlib import Path
here = Path(sys.argv[1])
sys.path.insert(0, str(here))
from make_manifest import pi_rom_layout
asset = (here / "build/fsroot/probe_rom2_pi.bin").read_bytes()
base, offset, value = pi_rom_layout(Path(sys.argv[2]).read_bytes(), asset)
print(f"{base:08x} {offset:04x} {value:08x}")
PY
)
read -r PI_ASSET_BASE PI_SOURCE_OFFSET PI_CRC <<< "$PI_LAYOUT"
echo "PI bootstrap layout: base=0x$PI_ASSET_BASE source_offset=0x$PI_SOURCE_OFFSET crc=0x$PI_CRC"

# Rebuild with the CRC for the actual linked asset window. The second pass is
# required because changing the expected value can itself affect ROM layout.
make -C "$HERE" clean all "PI_EXPECTED_CRC=0x$PI_CRC"
cp "$HERE/t64_probe_rom2.z64" "$HERE/build/t64_probe_rom2.z64"
python3 benchmarks/n64/patch_telemetry_rom_header.py "$HERE/build/t64_probe_rom2.z64"
python3 - "$HERE" "$HERE/build/t64_probe_rom2.z64" "$PI_ASSET_BASE" "$PI_SOURCE_OFFSET" "$PI_CRC" <<'PY'
import sys
from pathlib import Path
here = Path(sys.argv[1])
sys.path.insert(0, str(here))
from make_manifest import pi_rom_layout
asset = (here / "build/fsroot/probe_rom2_pi.bin").read_bytes()
base, offset, value = pi_rom_layout(Path(sys.argv[2]).read_bytes(), asset)
expected = (int(sys.argv[3], 16), int(sys.argv[4], 16), int(sys.argv[5], 16))
actual = (base, offset, value)
if actual != expected:
    raise SystemExit(f"PI asset layout changed between passes: {expected!r} -> {actual!r}")
print(f"PI final layout stable: base={base:#010x} source_offset={offset:#x} crc={value:08x}")
PY
python3 "$HERE/make_manifest.py" --rom "$HERE/build/t64_probe_rom2.z64"
python3 - "$HERE/build/t64_probe_rom2.z64" "$HERE/run_manifest.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
rom = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["rom"]["sha256"] = hashlib.sha256(rom.read_bytes()).hexdigest()
manifest["rom"]["bytes"] = rom.stat().st_size
manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"ROM={rom}\nSHA256={manifest['rom']['sha256']}\nBYTES={manifest['rom']['bytes']}")
PY
