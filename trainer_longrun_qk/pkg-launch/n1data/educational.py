"""Read absolute Compass row substitutions without materializing token planes."""
from collections import Counter
import json
from pathlib import Path
import struct

from n1stack.manifest import file_sha256


def substitutions(spec, *, base_sha, start, stop, rows):
    """Only interior updates may change, preserving the parent and final batches."""
    folder = Path(spec["path"])
    log = folder / "manifest.json"
    pairs = folder / "pairs.u32le"
    if not folder.is_absolute() or file_sha256(log) != spec["manifest_sha256"]:
        raise ValueError("Wrong educational mix manifest")
    meta = json.loads(log.read_bytes())
    width = meta["update_rows"]
    if (meta["format"] != "absolute-row-pairs-u32le-v1" or width != 64
            or meta["compass_manifest_sha256"] != base_sha
            or meta["control_interval"] != [start, stop]
            or meta["replacement_interval"] != [start + width, stop - width]
            or meta["reserved_interval"] != [stop, stop + width]
            or meta["replacements_per_update"] != 4
            or meta["recipient_domain"] != "fineweb" or meta["donor_domain"] != "cosmopedia"
            or file_sha256(pairs) != meta["pairs_sha256"]):
        raise ValueError("Educational mix must match the control and its interior row plan")
    raw = pairs.read_bytes()
    count = 4 * ((stop - start) // width - 2)
    if (not 0 < count == meta["pair_count"] or not len(raw) == meta["pair_bytes"] == 8 * count
            or start % width or stop % width):
        raise ValueError("Wrong educational row count")
    mapping = dict(struct.iter_unpack("<II", raw))
    lo, hi = meta["donor_interval"]
    if (len(mapping) != count or len(set(mapping.values())) != count
            or not stop + width <= lo < hi <= rows
            or any(not lo <= donor < hi for donor in mapping.values())
            or Counter(i // width for i in mapping) !=
               {i: 4 for i in range(start // width + 1, stop // width - 1)}):
        raise ValueError("Expected four distinct source swaps per interior batch and unique future donors")
    return mapping
