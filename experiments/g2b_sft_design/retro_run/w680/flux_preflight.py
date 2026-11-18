#!/usr/bin/env python3
"""Read-only W680 installed-Linux cutover checks; not a lease or launcher."""
import argparse
import csv
import json
import platform
import re
import shlex
import socket
import subprocess
from pathlib import Path

UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
GPU_MODELS = {"NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3070"}
GPU_FIELDS = "uuid,name,pci.bus_id,driver_version"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def command(*args):
    return subprocess.check_output(args, text=True, timeout=15)


def read_os_release():
    fields = {}
    for line in Path("/etc/os-release").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            fields[key] = shlex.split(value)[0] if value else ""
    return fields


def check_storage(mount, disks, protected_serial):
    root = mount["filesystems"]
    require(len(root) == 1 and root[0]["fstype"] == "zfs", "root is not installed ZFS")
    dataset = root[0]["source"]
    require(bool(re.fullmatch(r"[\w.:-]+(?:/[\w.:-]+)+", dataset)),
            "missing ZFS root dataset")
    matched = [d for d in disks["blockdevices"]
               if d["type"] == "disk" and (d["serial"] or "").strip() == protected_serial]
    require(len(matched) == 1, "protected disk serial missing or ambiguous")

    def check_unmounted(device):
        require(not any(device["mountpoints"] or []), "protected disk or descendant mounted")
        for child in device.get("children", []):
            check_unmounted(child)

    check_unmounted(matched[0])
    return dataset


def check_gpus(gpu_text, compute_text, active_graphics):
    devices = [dict(zip(GPU_FIELDS.split(","), row, strict=True))
               for row in csv.reader(gpu_text.splitlines(), skipinitialspace=True) if row]
    require(len(devices) == 2 and {g["name"] for g in devices} == GPU_MODELS,
            "3090/3070 inventory mismatch")
    require(all(UUID.fullmatch(g["uuid"]) and g["pci.bus_id"] and g["driver_version"]
                for g in devices), "invalid GPU identity")
    require(len({g["uuid"] for g in devices}) == len({g["pci.bus_id"] for g in devices}) == 2,
            "duplicate GPU identity")
    require(not compute_text.strip(), "compute process present or compute query ambiguous")
    require(active_graphics == "0", "graphics/display active or status ambiguous")
    return devices


def collect(serial):
    require(platform.system() == "Linux" and socket.gethostname().split(".")[0] == "flux",
            "not the flux Linux host")
    release = read_os_release()
    require(release.get("ID") == "ubuntu" and release.get("VERSION_ID") == "26.04",
            "expected Ubuntu 26.04 release family")
    mount = json.loads(command("findmnt", "-J", "-o", "SOURCE,FSTYPE", "--mountpoint", "/"))
    disks = json.loads(command("lsblk", "-J", "-T", "-o", "NAME,TYPE,SERIAL,MOUNTPOINTS"))
    root = check_storage(mount, disks, serial)
    pool = command("zpool", "list", "-H", "-o", "name,health", root.split("/")[0]).split()
    require(pool == [root.split("/")[0], "ONLINE"], "root pool not online")
    require(command("zpool", "status", "-x", pool[0]).strip() == f"pool '{pool[0]}' is healthy",
            "ZFS health check did not confirm healthy root pool")
    query = lambda fields: command("nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader")
    display = query("display_active").splitlines()
    devices = check_gpus(query(GPU_FIELDS),
                         command("nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                 "--format=csv,noheader"),
                         "0" if display == ["Disabled", "Disabled"] else "unknown")
    return {"scope": "read-only snapshot, not lease/admission or hardware qualification",
            "hostname": socket.gethostname(), "ubuntu": release["VERSION_ID"],
            "kernel": platform.release(), "root": root, "pool": pool[1],
            "protected_disk": "present and unmounted", "gpus": devices,
            "compute": "none observed", "displays": "disabled"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protected-serial", required=True,
                        help="P4600 serial from the independently verified Windows inventory")
    args = parser.parse_args()
    try:
        require(bool(args.protected_serial.strip()), "empty protected serial")
        print(json.dumps(collect(args.protected_serial.strip()), indent=2, sort_keys=True))
    except (ValueError, OSError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"preflight denied: {exc}\n")


if __name__ == "__main__":
    main()
