"""Optional MiniMalloc proposal for simultaneously live, guarded slots in one gap."""

import csv
import io
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def proposer(binary, scratch, *, seconds=1):
    """Return a joint_placement proposer. Scratch is an explicit caller directory."""
    binary = Path(binary).resolve()
    scratch = Path(scratch)
    if not isinstance(seconds, int) or seconds <= 0:
        raise ValueError("MiniMalloc timeout must be positive whole seconds")

    def propose(specs, lo, hi):
        geometry = {(s["alignment"], s["guard_before"]) for s in specs}
        if len(geometry) != 1 or any("windows" in s for s in specs):
            return None
        (align, before), = geometry
        origin = ((lo + before + align - 1) // align) * align - before
        if origin >= hi:
            return None
        table = io.StringIO()
        rows = csv.writer(table)
        rows.writerow(("id", "lower", "upper", "size", "alignment", "gaps"))
        for i, s in enumerate(specs):
            rows.writerow((i, 0, 1, before + s["size"] + s["guard_after"], align, ""))
        try:
            with TemporaryDirectory(prefix="minimalloc-", dir=scratch) as run:
                source, target = Path(run) / "request.csv", Path(run) / "response.csv"
                source.write_text(table.getvalue())
                subprocess.run(
                    [str(binary), f"--capacity={hi-origin}", f"--input={source}",
                     f"--output={target}", "--validate", f"--timeout={seconds}s"],
                    check=True, capture_output=True, timeout=seconds + 1,
                )
                with target.open(newline="") as response:
                    offsets = {}
                    for row in csv.DictReader(response):
                        i, offset = int(row["id"]), int(row["offset"])
                        if i in offsets or i < 0 or i >= len(specs) or offset < 0:
                            return None
                        offsets[i] = offset
                if len(offsets) != len(specs):
                    return None
        except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError):
            return None
        return {s["id"]: origin + offsets[i] + before for i, s in enumerate(specs)}

    return propose
