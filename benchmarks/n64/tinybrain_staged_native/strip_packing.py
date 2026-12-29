"""Choose a linked mixed-v6 Q4 implementation from a shared measured score."""
import json
from pathlib import Path

from codesign.tick_e2e.program_packing import Kernel, Visit, pack
from joint_strip_v8 import profiles, footprint, ROLES


def select(score, *, imem=2048, dmem=4096):
    """Minimize aggregate Q4 time across the matched prompt and all decisions.

    The reader uses one global mode, so a candidate is the entire six-role
    family. Measured envelopes include reload and fold. This ranks Q4 time,
    not total answer time. A smaller budget is a design sensitivity only.
    """
    if not score["matched"] or score["run_mismatches"]:
        raise ValueError("need matched strip captures")

    def capture(key):
        item, = score[key]["captures"].values()
        return item["result"]

    measured = profiles(capture("baseline"), capture("strip"))
    options = []
    expected = {(phase, role, shape[0]) for phase in range(1,5) for role, shape in ROLES.items()}
    for name, rows in measured.items():
        if rows.keys() != expected or any(r.calls <= 0 or r.ticks <= 0 for r in rows.values()):
            raise ValueError("incomplete Q4 call evidence")
        shapes = [footprint(name, width) for width, _ in ROLES.values()]
        if any(x["imem"][0] != 0 or x["imem"][1] > x["imem_window"][1] for x in shapes):
            raise ValueError("Q4 is linked at PC zero in the low window")
        options.append(Kernel(name, max(x["imem"][1] for x in shapes),
                              max(end for x in shapes for _,end in x["dmem"].values()),
                              sum(row.ticks for row in rows.values())))
    choice = pack({"q4":options}, [Visit(("q4",))], pages=1, swap=0,
                  imem=imem, dmem=dmem)
    if not choice.get("implementations"):
        raise ValueError(f"no Q4 pack returned ({choice['status']})")
    return choice["implementations"]["q4"], options


def build_arm(source):
    name, options = select(json.loads(Path(source).read_text()))
    print("Q4 measured project Count", {k.name:k.ticks for k in options}, "selected", name)
    return name


if __name__ == "__main__":
    import sys
    score = json.loads(Path(sys.argv[1]).read_text())
    for imem, dmem in ((2048, 4096), (824, 4096), (2048, 4048)):
        print(imem, dmem, select(score, imem=imem, dmem=dmem))

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
