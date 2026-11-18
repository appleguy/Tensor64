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
