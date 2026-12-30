"""Bind a prompt to an emitted rolling v6 guest, independent of placement policy."""
import json
from pathlib import Path
import re

from joint_prompt_v8 import Workload, bind_series
from resident_frequency_build import edit


class RollingWorkload(Workload):
    @property
    def position(self):
        return len(self.prompt)

    @property
    def suffix(self):
        return "_" + self.name

    def apply(self, unit, data):
        # Operator cost instrumentation lives in the kernel translation unit.
        if "static struct jcost_bin jcost_bins[5][11]" in data:
            data = edit(data, "jcost_bins[5][11]", f"jcost_bins[{self.cap+2}][11]")
            data = edit(data, "i < 5 && role < 11", "i < sizeof jcost_bins/sizeof *jcost_bins && role < 11")
        if unit.name != "native.c":
            return data
        data = bind_series(data, self)
        # Index 0 is setup. Each phase charges its own counters. Session
        # snapshots also include the final edge, including on early STOP.
        for key in ("jva_counts", "jvx_counts", "jvr_count", "jip_bins", "dc_bins", "sc_uses"):
            if key+"[5]" in data:
                data = edit(data, key+"[5]", key+"[JP_PHASES+1]")
        data = edit(data, "jvs_edges[6]", "jvs_edges[JP_BOUNDARIES]")
        data = data.replace("rh.phase>=5", "rh.phase>JP_PHASES")
        return data.replace(" b18", " "+self.name)


def load(path):
    doc = json.loads(Path(path).read_text())
    if (not isinstance(doc, dict) or set(doc) != {"schema", "name", "prompt", "cap"}
            or doc["schema"] != "tinybrain-workload-v1"):
        raise ValueError("expected tinybrain-workload-v1 prompt and decision cap")
    name, prompt, cap = doc["name"], doc["prompt"], doc["cap"]
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("invalid workload suffix")
    # This reader batches one tile and skips the first n-1 final-layer rows.
    if (not isinstance(prompt, list) or not 1 <= len(prompt) <= 32
            or any(type(t) is not int or not 0 <= t < 32000 for t in prompt)):
        raise ValueError("expected one prompt tile of v6 vocabulary IDs")
    if type(cap) is not int or cap < 1 or len(prompt) + cap + 1 > 128:
        raise ValueError("prompt, first prediction and decisions must fit 128 tokens")
    return RollingWorkload(name, tuple(prompt), cap)


# tensor64-console · GPT-6 · 01a2befd-fafc-78b0-838a-f6a960f02b7d · trial-r79.1
