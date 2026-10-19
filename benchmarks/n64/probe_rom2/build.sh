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
python3 "$HERE/make_manifest.py"
make -C "$HERE" clean all
cp "$HERE/t64_probe_rom2.z64" "$HERE/build/t64_probe_rom2.z64"
python3 benchmarks/n64/patch_telemetry_rom_header.py "$HERE/build/t64_probe_rom2.z64"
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
