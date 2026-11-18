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


def check_pool_devices(status, disks, protected_serial, root_pool, resolve):
    """Check the flat OpenZFS 2.4 inventory, including spares/logs/cache."""
    version = status["output_version"]
    require(version["command"] == "zpool status" and version["vers_major"] == 0,
            "unknown ZFS status schema")

    def paths(nodes):
        for node in nodes:
            path = node["path"]
            require(isinstance(path, str) and path.startswith("/dev/"),
                    "incomplete device path inventory")
            yield path
            yield from paths(node.get("children", []))

    all_paths = set(paths(disks["blockdevices"]))
    protected_nodes = [node for node in disks["blockdevices"]
                       if node["type"] == "disk" and (node["serial"] or "").strip() == protected_serial]
    require(len(protected_nodes) == 1, "protected disk serial missing or ambiguous")
    protected = set(paths(protected_nodes))
    pools = status["pools"]
    require(root_pool in pools, "ZFS inventory lacks the root pool")
    checked = 0
    for name, pool in pools.items():
        leaves = 0
        for vdev in pool["vdevs"].values():
            require("vdevs" not in vdev, "expected flat ZFS vdev inventory")
            kind = vdev.get("vdev_type")
            if "path" not in vdev:
                require(kind in {"root", "mirror", "raidz", "draid", "replacing", "spare"}
                        or (kind is None and vdev.get("name") == name),
                        "ZFS vdev has no checkable path")
                continue
            path = vdev["path"]
            require(kind == "disk" and isinstance(path, str) and path.startswith("/dev/"),
                    "ZFS vdev is not a checkable block device")
            path = resolve(path)
            require(path in all_paths, "ZFS vdev absent from block inventory")
            require(path not in protected, "protected disk or descendant in imported ZFS pool")
            leaves += 1
        require(leaves > 0, "ZFS pool has no checkable block devices")
        checked += leaves
    return checked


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
    disks = json.loads(command("lsblk", "-J", "-T", "-o", "NAME,PATH,TYPE,SERIAL,MOUNTPOINTS"))
    root = check_storage(mount, disks, serial)
    vdev_count = check_pool_devices(
        json.loads(command("zpool", "status", "-j", "--json-flat-vdevs", "-LP")),
        disks, serial, root.split("/")[0], lambda path: str(Path(path).resolve(strict=True)))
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
            "protected_disk": "present, unmounted and absent from imported pool devices",
            "imported_pool_device_entries_checked": vdev_count, "gpus": devices,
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
