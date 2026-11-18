import pytest

from flux_preflight import check_gpus, check_storage

ZFS = {"filesystems": [{"fstype": "zfs", "source": "rpool/ROOT/ubuntu"}]}
GPU_QUERY = """GPU-01234567-1234-1234-1234-0123456789ab, NVIDIA GeForce RTX 3090, 00000000:01:00.0, 595.1
GPU-11234567-1234-1234-1234-0123456789ab, NVIDIA GeForce RTX 3070, 00000000:02:00.0, 595.1
"""


def disks(mount=None):
    return {"blockdevices": [{"type": "disk", "serial": "disk-P4600",
                               "mountpoints": [None], "children": [
                                   {"type": "part", "mountpoints": [mount]}
                               ]}]}


def test_matches_p4600_identity_and_descendants():
    assert check_storage(ZFS, disks(), "disk-P4600") == "rpool/ROOT/ubuntu"
    with pytest.raises(ValueError, match="mounted"):
        check_storage(ZFS, disks("/mnt/windows"), "disk-P4600")
    with pytest.raises(ValueError, match="missing or ambiguous"):
        check_storage(ZFS, disks(), "unexpected")


def test_live_overlay_is_not_installed_system():
    live = {"filesystems": [{"fstype": "overlay", "source": "none"}]}
    with pytest.raises(ValueError, match="not installed ZFS"):
        check_storage(live, disks(), "disk-P4600")


def test_gpu_pair_is_by_uuid_not_ordinal():
    assert [g["name"][-4:] for g in check_gpus(GPU_QUERY, "", "0")] == ["3090", "3070"]
    duplicate = GPU_QUERY.replace("GPU-1123", "GPU-0123")
    with pytest.raises(ValueError, match="duplicate"):
        check_gpus(duplicate, "", "0")


@pytest.mark.parametrize("jobs, graphics, message", [
    ("GPU-01234567-1234-1234-1234-0123456789ab, 999", "0", "compute process"),
    ("", "unknown", "graphics/display"),
])
def test_no_reclaim_on_activity(jobs, graphics, message):
    with pytest.raises(ValueError, match=message):
        check_gpus(GPU_QUERY, jobs, graphics)


def storage_inventory():
    p4600 = disks()["blockdevices"][0]
    p4600["path"] = "/dev/nvme1n1"
    p4600["children"][0]["path"] = "/dev/nvme1n1p1"
    return {"blockdevices": [p4600, {"type": "disk", "serial": "disk-A",
                                    "path": "/dev/nvme0n1", "mountpoints": [],
                                    "children": [{"type": "part", "path": "/dev/nvme0n1p7",
                                                  "mountpoints": []}]}]}


def pool_status():
    return {"output_version": {"command": "zpool status", "vers_major": 0, "vers_minor": 1},
            "pools": {"rpool": {"vdevs": {"rpool": {"name": "rpool"},
                                        "root-dev": {"path": "/dev/nvme0n1p7",
                                                     "vdev_type": "disk"}}}}}


def test_disjoint_zfs_inventory():
    from flux_preflight import check_pool_devices
    assert check_pool_devices(pool_status(), storage_inventory(),
                              "disk-P4600", "rpool", str) == 1


@pytest.mark.parametrize("vdev_class", ["normal", "log", "special", "dedup", "l2cache", "spare"])
def test_unmounted_p4600_still_denied_as_pool_device(vdev_class):
    from flux_preflight import check_pool_devices
    status = pool_status()
    status["pools"]["other"] = {"vdevs": {
        "p4600": {"vdev_type": "disk", "class": vdev_class, "path": "/dev/disk/by-partuuid/protected"}
    }}
    disks_ = storage_inventory()
    assert check_storage(ZFS, disks_, "disk-P4600") == "rpool/ROOT/ubuntu"
    with pytest.raises(ValueError, match="protected disk or descendant in imported ZFS"):
        check_pool_devices(status, disks_, "disk-P4600", "rpool", lambda path: (
            "/dev/nvme1n1p1" if path.endswith("/protected") else path))


@pytest.mark.parametrize("vdev, message", [
    ({"vdev_type": "disk"}, "no checkable path"),
    ({"vdev_type": "disk", "path": "/dev/unlisted"}, "absent from block"),
    ({"vdev_type": "file", "path": "/dev/loop0"}, "not a checkable block device"),
    ({"name": "rpool", "vdevs": {}}, "expected flat"),
])
def test_ambiguous_vdev_inventory_fails_closed(vdev, message):
    from flux_preflight import check_pool_devices
    status = pool_status()
    status["pools"]["rpool"]["vdevs"]["extra"] = vdev
    with pytest.raises(ValueError, match=message):
        check_pool_devices(status, storage_inventory(), "disk-P4600", "rpool", str)
