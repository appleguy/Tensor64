"""W680 Windows hybrid-core discovery and process affinity helpers.

`GetLogicalProcessorInformationEx(RelationProcessorCore)` reports the
EfficiencyClass for each logical processor. Higher classes have higher
intrinsic performance; on the W680 12900K the P-cores are class 1 and E-cores
are class 0. A process affinity mask applies to its main and compile threads.
"""
from __future__ import annotations

import ctypes
import struct
import sys


def parse_processor_core_records(buffer: bytes) -> dict[int, tuple[int, ...]]:
    """Parse x64 SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX core records."""
    classes: dict[int, set[int]] = {}
    offset = 0
    while offset < len(buffer):
        if len(buffer) - offset < 8:
            raise ValueError("truncated logical-processor record header")
        relationship, size = struct.unpack_from("<II", buffer, offset)
        if size < 8 or offset + size > len(buffer):
            raise ValueError("invalid logical-processor record size")
        if relationship == 0:  # RelationProcessorCore
            if size < 48:
                raise ValueError("truncated processor-core relationship")
            efficiency_class = buffer[offset + 9]
            group_count = struct.unpack_from("<H", buffer, offset + 30)[0]
            if group_count < 1 or size < 32 + 16 * group_count:
                raise ValueError("invalid processor-core group mask")
            for index in range(group_count):
                mask, group = struct.unpack_from("<QH", buffer, offset + 32 + 16 * index)
                cpus = classes.setdefault(efficiency_class, set())
                cpus.update(group * 64 + bit for bit in range(64) if mask & (1 << bit))
        offset += size
    if offset != len(buffer):
        raise ValueError("logical-processor buffer has trailing bytes")
    return {key: tuple(sorted(value)) for key, value in classes.items()}


def apply_process_affinity(role: str) -> dict[str, int | str | list[int]]:
    """Pin the current Windows process to all P-cores or all E-cores."""
    if role not in {"performance", "efficiency"}:
        raise ValueError("role must be 'performance' or 'efficiency'")
    if sys.platform != "win32":
        raise OSError("W680 core affinity is Windows-only")

    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel32.GetLogicalProcessorInformationEx
    query.argtypes = (wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD))
    query.restype = wintypes.BOOL
    length = wintypes.DWORD()
    query(0, None, ctypes.byref(length))
    if not length.value:
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_string_buffer(length.value)
    if not query(0, buffer, ctypes.byref(length)):
        raise ctypes.WinError(ctypes.get_last_error())
    classes = parse_processor_core_records(buffer.raw[: length.value])
    if len(classes) < 2:
        raise RuntimeError("heterogeneous P/E processor classes were not reported")
    efficiency_class = max(classes) if role == "performance" else min(classes)
    logical_cpus = list(classes[efficiency_class])
    if not logical_cpus or any(cpu >= 64 for cpu in logical_cpus):
        raise RuntimeError("process affinity supports only one Windows processor group")
    mask = sum(1 << cpu for cpu in logical_cpus)

    get_current = kernel32.GetCurrentProcess
    get_current.restype = wintypes.HANDLE
    set_mask = kernel32.SetProcessAffinityMask
    set_mask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    set_mask.restype = wintypes.BOOL
    if not set_mask(get_current(), mask):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "role": role,
        "logical_cpus": logical_cpus,
        "efficiency_class": efficiency_class,
        "mask_hex": f"0x{mask:016X}",
    }
