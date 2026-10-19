#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
PAYLOAD_DIR="$ROOT_DIR/dist/summercart64_payload"
HOST_TOOLS_DIR="$PAYLOAD_DIR/host-tools"
FIRMWARE_FILE="$PAYLOAD_DIR/sc64-firmware.bin"
MENU_FILE="$PAYLOAD_DIR/sc64menu.n64"
DEPLOYER_ARCHIVE="$HOST_TOOLS_DIR/sc64-deployer-macos.tgz"
DEPLOYER_FILE="$HOST_TOOLS_DIR/sc64deployer"
BENCHMARK_FILE="$PAYLOAD_DIR/Falcon-H1-SC64-Benchmark.z64"
EXTRACTOR_FILE="$HOST_TOOLS_DIR/extract_hardware_telemetry.py"
STATUS_COMPARE_FILE="$HOST_TOOLS_DIR/compare_status_indicator.py"
FIRMWARE_VERSION=""

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

require_main_only_checkout() {
    [ -x "$ROOT_DIR/scripts/check_upstream_main_only.sh" ] || die "Repository guard script is missing or not executable."
    (cd "$ROOT_DIR" && ./scripts/check_upstream_main_only.sh) || die "Repository guard failed; stopping before project work."
}

usage() {
    cat <<'EOF'
SummerCart64 setup for macOS

Usage:
  bash scripts/setup_summercart64_macos.sh [prepare]
  bash scripts/setup_summercart64_macos.sh setup diskN
  bash scripts/setup_summercart64_macos.sh write-sd diskN
  bash scripts/setup_summercart64_macos.sh usb-check
  bash scripts/setup_summercart64_macos.sh usb-update

Commands:
  prepare       Download latest official SC64 firmware/menu/deployer and build
                the Falcon-H1 physical-hardware benchmark ROM. This is the
                default and does not touch a disk or flashcart.
  setup diskN   Prepare payload, then format the selected removable disk as
                MBR + exFAT and copy the menu and benchmark ROM. Erases data.
  write-sd diskN
                Format/copy using an already prepared payload. Requires typing
                the exact confirmation shown by the script.
  usb-check     List SummerCart64 devices visible to the official deployer.
  usb-update    Back up the connected cart firmware, then interactively update
                it to the latest official firmware in the prepared payload.

Use the whole-disk identifier from `diskutil list external physical`, such as
`disk24`, never a partition like `disk24s1`. The script rejects internal,
virtual, non-removable, and over-2-TB targets.
EOF
}

require_macos() {
    [ "$(uname -s)" = "Darwin" ] || die "This setup script targets macOS."
    command -v python3 >/dev/null 2>&1 || die "python3 is required."
    command -v curl >/dev/null 2>&1 || die "curl is required."
    command -v shasum >/dev/null 2>&1 || die "shasum is required."
}

resolve_latest_asset() {
    python3 - "$1" "$2" <<'PY'
import json
import sys
from urllib.request import Request, urlopen

repo, template = sys.argv[1:]
request = Request(
    "https://api.github.com/repos/{}/releases/latest".format(repo),
    headers={"Accept": "application/vnd.github+json", "User-Agent": "Tensor64-SC64-setup"},
)
with urlopen(request, timeout=30) as response:
    release = json.load(response)
tag = release["tag_name"]
asset_name = template.replace("@TAG@", tag)
asset = next((entry for entry in release.get("assets", []) if entry["name"] == asset_name), None)
if asset is None:
    raise SystemExit("Latest release {} has no asset {}".format(tag, asset_name))
print("{}\t{}\t{}".format(tag, asset["browser_download_url"], asset.get("digest") or ""))
PY
}

verify_published_digest() {
    asset_path=$1
    release_digest=$2
    [ -n "$release_digest" ] || return 0
    expected_sha=$(printf '%s' "$release_digest" | sed 's/^sha256://')
    actual_sha=$(shasum -a 256 "$asset_path" | awk '{print $1}')
    [ "$expected_sha" = "$actual_sha" ] || die "SHA-256 mismatch for $asset_path"
}

write_manifest() {
    python3 - "$PAYLOAD_DIR" "$FIRMWARE_VERSION" "$FIRMWARE_URL" "$FIRMWARE_DIGEST" \
        "$MENU_VERSION" "$MENU_URL" "$MENU_DIGEST" "$DEPLOYER_VERSION" "$DEPLOYER_URL" <<'PY'
import hashlib
import json
import os
import sys

payload, firmware_version, firmware_url, firmware_digest, menu_version, menu_url, menu_digest, deployer_version, deployer_url = sys.argv[1:]
files = {
    "firmware": os.path.join(payload, "sc64-firmware.bin"),
    "menu": os.path.join(payload, "sc64menu.n64"),
    "deployer_archive": os.path.join(payload, "host-tools", "sc64-deployer-macos.tgz"),
    "deployer": os.path.join(payload, "host-tools", "sc64deployer"),
    "benchmark_rom": os.path.join(payload, "Falcon-H1-SC64-Benchmark.z64"),
    "telemetry_extractor": os.path.join(payload, "host-tools", "extract_hardware_telemetry.py"),
    "status_compare": os.path.join(payload, "host-tools", "compare_status_indicator.py"),
}
hashes = {}
for name, path in files.items():
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    hashes[name] = {"file": os.path.relpath(path, payload), "sha256": digest.hexdigest()}
manifest = {
    "firmware": {"version": firmware_version, "url": firmware_url, "published_sha256": firmware_digest or None},
    "menu": {"version": menu_version, "url": menu_url, "published_sha256": menu_digest or None},
    "deployer": {"version": deployer_version, "url": deployer_url},
    "files": hashes,
}
with open(os.path.join(payload, "manifest.json"), "w", encoding="utf-8") as destination:
    json.dump(manifest, destination, indent=2, sort_keys=True)
    destination.write("\n")
PY
}

prepare_payload() {
    require_macos
    require_main_only_checkout
    mkdir -p "$HOST_TOOLS_DIR" "$PAYLOAD_DIR/backups"

    printf 'Resolving latest official SummerCart64 firmware and deployer...\n'
    firmware_meta=$(resolve_latest_asset "Polprzewodnikowy/SummerCart64" "sc64-firmware-@TAG@.bin")
    IFS="$(printf '\t')" read -r FIRMWARE_VERSION FIRMWARE_URL FIRMWARE_DIGEST <<< "$firmware_meta"

    deployer_meta=$(resolve_latest_asset "Polprzewodnikowy/SummerCart64" "sc64-deployer-macos-@TAG@.tgz")
    IFS="$(printf '\t')" read -r DEPLOYER_VERSION DEPLOYER_URL DEPLOYER_DIGEST <<< "$deployer_meta"
    [ "$DEPLOYER_VERSION" = "$FIRMWARE_VERSION" ] || die "Firmware and deployer latest release versions differ."

    printf 'Resolving latest official N64FlashcartMenu...\n'
    menu_meta=$(resolve_latest_asset "Polprzewodnikowy/N64FlashcartMenu" "sc64menu.n64")
    IFS="$(printf '\t')" read -r MENU_VERSION MENU_URL MENU_DIGEST <<< "$menu_meta"

    printf 'Downloading firmware %s, menu %s, and deployer %s...\n' \
        "$FIRMWARE_VERSION" "$MENU_VERSION" "$DEPLOYER_VERSION"
    curl --fail --location --retry 2 --output "$FIRMWARE_FILE" "$FIRMWARE_URL"
    curl --fail --location --retry 2 --output "$MENU_FILE" "$MENU_URL"
    curl --fail --location --retry 2 --output "$DEPLOYER_ARCHIVE" "$DEPLOYER_URL"
    verify_published_digest "$FIRMWARE_FILE" "$FIRMWARE_DIGEST"
    verify_published_digest "$MENU_FILE" "$MENU_DIGEST"
    verify_published_digest "$DEPLOYER_ARCHIVE" "$DEPLOYER_DIGEST"

    rm -f "$DEPLOYER_FILE"
    tar -xzf "$DEPLOYER_ARCHIVE" -C "$HOST_TOOLS_DIR" sc64deployer
    chmod 755 "$DEPLOYER_FILE"
    "$DEPLOYER_FILE" firmware info "$FIRMWARE_FILE"
    require_main_only_checkout
    cp "$ROOT_DIR/benchmarks/n64/extract_hardware_telemetry.py" "$EXTRACTOR_FILE"
    require_main_only_checkout
    cp "$ROOT_DIR/benchmarks/n64/compare_status_indicator.py" "$STATUS_COMPARE_FILE"

    if [ -z "$(printenv N64_INST 2>/dev/null || true)" ]; then
        N64_INST="$HOME/.local/share/n64-toolchain"
    else
        N64_INST=$(printenv N64_INST)
    fi
    [ -x "$N64_INST/bin/n64tool" ] || die "N64 toolchain not found at $N64_INST. Set N64_INST to the libdragon toolchain directory."
    export N64_INST
    export PATH="$N64_INST/bin:$PATH"
    T64_WORK="${T64_WORK:-/Volumes/NVM/AI Coding Projects/Tensor64-work}"
    build_dir="$T64_WORK/n64build/n64build_sc64_setup_$(date +%Y%m%d%H%M%S)_$$"

    printf 'Building the 8 MiB Expansion Pak Falcon telemetry ROM...\n'
    require_main_only_checkout
    (
        cd "$ROOT_DIR/benchmarks/n64"
        make -j4 BUILD_DIR="$build_dir" \
            MODEL_HARDWARE_TELEMETRY=1 MODEL_FALCON_DECODER=1 \
            FALCON_STATUS_INDICATOR=1 FALCON_DEV_RELAUNCH=1 FALCON_PI_QUALIFY=1 \
            FALCON_PIN_SLABS=0 \
            MODEL_WEIGHTS_FILE=../../data/falcon-h1-tiny-90m-g64.t64f \
            SMOL_MAX_NEW=24 SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=1 \
            SMOL_PI_LAT=5 SMOL_PI_PWD=12 SMOL_PI_PGS=15 SMOL_PI_RLS=2 \
            FALCON_EXTRA=-DT64_FALCON_FINE_PROFILE=1
    )
    require_main_only_checkout
    cp "$ROOT_DIR/benchmarks/n64/hardware_telemetry.z64" "$BENCHMARK_FILE"

    cat > "$PAYLOAD_DIR/README_SETUP.txt" <<'EOF'
SummerCart64 Falcon-H1 hardware setup payload

SD card files:
  sc64menu.n64                         Official N64FlashcartMenu for SummerCart64
  Tensor64/Falcon-H1-SC64-Benchmark.z64
                                       Falcon-H1 hardware telemetry benchmark

The benchmark begins when selected in the menu. It runs the fixed 24-token
Falcon prompt with an infrequent 12-cell logit-margin status indicator, then
physical cartridge PI/DMA sweeps using real model slabs. It writes a T64HW02
result to the ROM's 32 KiB SRAM save. An 8 MiB Expansion Pak is required. The
standard measurement build uses zero pinned vocabulary slabs and does not
change the SC64's PI timing settings. It includes SC64 AUX developer relaunch
support at explicit safe points.

The prepared payload folder on the Mac also contains a comparer for
indicator-on/off captures. The SD card only needs the menu and benchmark ROM.
Build an off variant with `FALCON_STATUS_INDICATOR=0`, run both ROMs under the
same conditions, extract both saves, and compare with
`compare_status_indicator.py`.

The current official menu release does not cold-start a selected ROM. Choose
Tensor64/Falcon-H1-SC64-Benchmark.z64 in the menu to start it. The old autoload
feature is no longer included in the stock menu release.

The SC64 firmware update is performed over USB-C, not from the N64 menu. The
prepared payload folder on the Mac contains the official firmware and macOS
sc64deployer. From the Tensor64 checkout, run
`bash scripts/setup_summercart64_macos.sh usb-update`; it checks the device,
backs up the current firmware, and asks before flashing. Keep the cart
connected until the update finishes. The `host-tools` folder is on the Mac,
not on the SD card.

After a run, power off the N64 and connect the cart to the Mac over USB-C.
From the prepared payload folder on the Mac, export its save with:
  host-tools/sc64deployer download save /path/to/telemetry.sav
Then decode the saved T64HW02 capture with:
  python3 host-tools/extract_hardware_telemetry.py /path/to/telemetry.sav -o telemetry.csv

The payload directory on the Mac has manifest.json with release URLs and
SHA-256 hashes; a copy is on the SD card at Tensor64/manifest.json. Upstream
publishes a digest for some assets; a local hash is recorded for every file.
EOF

    require_main_only_checkout
    write_manifest
    printf '\nPayload ready: %s\n' "$PAYLOAD_DIR"
    printf '  Firmware: %s\n  Menu: %s\n  Benchmark: %s\n' \
        "$FIRMWARE_VERSION" "$MENU_VERSION" "$BENCHMARK_FILE"
}

validate_disk_target() {
    disk_id=$1
    [[ "$disk_id" =~ ^disk[0-9]+$ ]] || die "Use a whole-disk identifier like disk24, not /dev/disk24s1."
    disk_info=$(/usr/sbin/diskutil info -plist "$disk_id") || die "Cannot inspect $disk_id."
    printf '%s\n' "$disk_info" | python3 -c '
import plistlib, sys
d = plistlib.loads(sys.stdin.buffer.read())
size = int(d.get("TotalSize", d.get("Size", 0)))
checks = [
    (d.get("WholeDisk") is True, "target is not a whole disk"),
    (d.get("Internal") is False, "target is internal"),
    (d.get("VirtualOrPhysical") == "Physical", "target is not physical media"),
    (d.get("RemovableMedia") is True, "target is not reported as removable"),
    (128 * 1024 * 1024 <= size <= 2 * 1024 * 1024 * 1024 * 1024, "capacity is outside the SC64-supported 128 MiB–2 TiB range"),
]
for ok, message in checks:
    if not ok:
        raise SystemExit("Refusing to format: " + message)
print("Validated removable physical whole disk: {} ({:.1f} GB), {}, {}".format(
    d.get("DeviceIdentifier", "unknown"), size / 1e9,
    d.get("MediaName", "unknown media"), d.get("FilesystemUserVisibleName", "no recognized filesystem")))
'
    /usr/sbin/diskutil info "$disk_id"
}

write_sd_card() {
    require_macos
    [ -s "$MENU_FILE" ] && [ -s "$BENCHMARK_FILE" ] || die "Payload is incomplete. Run the prepare command first."
    disk_id=$1
    validate_disk_target "$disk_id"
    printf '\nThis will erase every partition and file on /dev/%s.\n' "$disk_id"
    printf 'Type exactly ERASE /dev/%s to continue: ' "$disk_id"
    read -r confirmation
    [ "$confirmation" = "ERASE /dev/$disk_id" ] || die "Confirmation did not match; disk left unchanged."

    sudo /usr/sbin/diskutil unmountDisk force "/dev/$disk_id"
    sudo /usr/sbin/diskutil partitionDisk "/dev/$disk_id" MBR ExFAT SC64 R
    partition_id="$disk_id"s1
    /usr/sbin/diskutil mount "$partition_id"
    partition_info=$(/usr/sbin/diskutil info -plist "$partition_id") || die "Cannot inspect formatted partition."
    mount_point=$(printf '%s\n' "$partition_info" | python3 -c 'import plistlib,sys; print(plistlib.loads(sys.stdin.buffer.read()).get("MountPoint", ""))')
    parent_disk=$(printf '%s\n' "$partition_info" | python3 -c 'import plistlib,sys; print(plistlib.loads(sys.stdin.buffer.read()).get("ParentWholeDisk", ""))')
    [ "$parent_disk" = "$disk_id" ] || die "Mounted volume does not belong to the selected disk; stopping before copy."
    case "$mount_point" in
        /Volumes/*) ;;
        *) die "Expected the new card at /Volumes; got '$mount_point'." ;;
    esac

    mkdir -p "$mount_point/Tensor64"
    cp "$MENU_FILE" "$mount_point/sc64menu.n64"
    cp "$BENCHMARK_FILE" "$mount_point/Tensor64/Falcon-H1-SC64-Benchmark.z64"
    cp "$PAYLOAD_DIR/manifest.json" "$mount_point/Tensor64/manifest.json"
    cp "$PAYLOAD_DIR/README_SETUP.txt" "$mount_point/README_Tensor64_Benchmark.txt"
    sync
    python3 - "$mount_point" "$PAYLOAD_DIR" <<'PY'
import hashlib
import json
import pathlib
import sys

mount = pathlib.Path(sys.argv[1])
payload = pathlib.Path(sys.argv[2])
manifest = json.loads((payload / "manifest.json").read_text(encoding="utf-8"))
checks = (
    (payload / "sc64menu.n64", mount / "sc64menu.n64", manifest["files"]["menu"]["sha256"]),
    (payload / "Falcon-H1-SC64-Benchmark.z64",
     mount / "Tensor64" / "Falcon-H1-SC64-Benchmark.z64",
     manifest["files"]["benchmark_rom"]["sha256"]),
)
for source, copied, expected in checks:
    actual = hashlib.sha256(copied.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit("SHA-256 verification failed for {}".format(copied))
    print("Verified {}: {} bytes, SHA-256 {}".format(
        copied.relative_to(mount), copied.stat().st_size, actual))
for source_name, target_name in (
    ("manifest.json", "Tensor64/manifest.json"),
    ("README_SETUP.txt", "README_Tensor64_Benchmark.txt"),
):
    source = payload / source_name
    copied = mount / target_name
    if copied.read_bytes() != source.read_bytes():
        raise SystemExit("Readback verification failed for {}".format(copied))
    print("Verified {}: byte-for-byte match".format(copied.relative_to(mount)))
PY
    sudo /usr/sbin/diskutil eject "/dev/$disk_id"
    printf '\nSD card prepared and ejected. Firmware update remains a separate USB step.\n'
}

check_usb() {
    [ -x "$DEPLOYER_FILE" ] || die "Run prepare first to download the official macOS sc64deployer."
    "$DEPLOYER_FILE" list
}

load_manifest_versions() {
    [ -s "$PAYLOAD_DIR/manifest.json" ] || die "Run prepare first to create the payload manifest."
    FIRMWARE_VERSION=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["firmware"]["version"])' "$PAYLOAD_DIR/manifest.json")
}

update_firmware() {
    require_macos
    [ -x "$DEPLOYER_FILE" ] && [ -s "$FIRMWARE_FILE" ] || die "Run prepare first to download the official macOS deployer and firmware."
    load_manifest_versions
    printf 'Connect only the target SummerCart64 with a USB Type-C data cable.\n'
    printf 'Checking for a cart before any firmware operation...\n'
    "$DEPLOYER_FILE" list || die "No SC64 was detected; no firmware backup or update was attempted."
    "$DEPLOYER_FILE" firmware info "$FIRMWARE_FILE"

    backup_dir="$PAYLOAD_DIR/backups"
    mkdir -p "$backup_dir"
    backup_file="$backup_dir/sc64-firmware-backup-$(date +%Y%m%d-%H%M%S).bin"
    printf 'Backing up the connected cart firmware to %s\n' "$backup_file"
    "$DEPLOYER_FILE" firmware backup "$backup_file"
    [ -s "$backup_file" ] || die "Firmware backup is missing or empty; update was not attempted."

    printf '\nAbout to flash official firmware %s. Do not unplug the USB cable during the update.\n' "$FIRMWARE_VERSION"
    printf 'Type exactly UPDATE %s to continue: ' "$FIRMWARE_VERSION"
    read -r confirmation
    [ "$confirmation" = "UPDATE $FIRMWARE_VERSION" ] || die "Confirmation did not match; cart firmware was not updated. Backup retained at $backup_file."
    "$DEPLOYER_FILE" firmware update "$FIRMWARE_FILE"
    printf 'Update command completed. Ten quick SC64 LED flashes indicate success.\n'
}

require_macos
if [ "$#" -eq 0 ]; then
    COMMAND=prepare
else
    COMMAND=$1
fi

case "$COMMAND" in
    help|-h|--help)
        usage
        ;;
    prepare)
        [ "$#" -le 1 ] || die "prepare takes no extra arguments."
        prepare_payload
        ;;
    setup)
        [ "$#" -eq 2 ] || die "Usage: setup diskN"
        prepare_payload
        write_sd_card "$2"
        ;;
    write-sd)
        [ "$#" -eq 2 ] || die "Usage: write-sd diskN"
        write_sd_card "$2"
        ;;
    usb-check)
        [ "$#" -eq 1 ] || die "usb-check takes no extra arguments."
        check_usb
        ;;
    usb-update)
        [ "$#" -eq 1 ] || die "usb-update takes no extra arguments."
        update_firmware
        ;;
    *)
        usage
        die "Unknown command: $COMMAND"
        ;;
esac
