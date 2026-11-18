#!/usr/bin/env bash
# Verify preserved SummerCart64 stock firmware WITHOUT opening the SC64 device.
# Never issues firmware backup/update, list, or settings/config commands.
set -euo pipefail

backup_dir="${T64_SC64_BACKUP_DIR:-/Volumes/NVM/Tensor64-Private/working/sc64_firmware_backup_20261111}"
deployer="${T64_SC64_DEPLOYER:-/Volumes/NVM/AI_Coding_Projects/Tensor64/dist/summercart64_payload/host-tools/sc64deployer}"
expected_sha=a18e37fa61f89293e0b71ba3f245ba79164c651238d77a0ed1ef46615e1f412a
expected_bytes=2179072

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        echo "No SHA-256 tool available" >&2; return 127
    fi
}

for name in read1.bin read2.bin; do
    file="$backup_dir/$name"
    test -r "$file" || { echo "MISSING $file" >&2; exit 2; }
    bytes="$(wc -c < "$file" | tr -d ' ')"
    sha="$(sha256_file "$file")"
    if [[ "$bytes" != "$expected_bytes" || "$sha" != "$expected_sha" ]]; then
        printf 'BACKUP_MISMATCH file=%s bytes=%s sha256=%s\n' "$file" "$bytes" "$sha" >&2
        exit 10
    fi
    printf 'BACKUP_OK file=%s bytes=%s sha256=%s\n' "$name" "$bytes" "$sha"
done
cmp -s "$backup_dir/read1.bin" "$backup_dir/read2.bin" ||
    { echo "BACKUP_PAIR_MISMATCH" >&2; exit 10; }

test -x "$deployer" || { echo "Deployer absent: $deployer" >&2; exit 3; }
# firmware info <path> is the offline package parser, not a cart query.
metadata="$("$deployer" firmware info "$backup_dir/read1.bin")"
grep -q 'MCU data present, length: 0x8000' <<< "$metadata"
grep -q 'FPGA data present, length: 0x2BFC0' <<< "$metadata"
grep -q 'Bootloader data present, length: 0x1E0000' <<< "$metadata"
printf '%s\n' 'OFFLINE_FIRMWARE_METADATA_OK'
printf '%s\n' 'PRESERVED_STOCK_VERIFY_PASS'
printf '%s\n' 'NOTE: sc64deployer firmware backup stages on cart SDRAM and resets state; not an authorized read-only operation.'
