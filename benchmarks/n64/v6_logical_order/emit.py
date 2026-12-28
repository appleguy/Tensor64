"""Compose the published benchmark code with the .65 logical-order probe."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_split_checkpoint"
PIN = "2ae9edec88fec8178ea6cf47e01f886cf1f57769"
TABLE = HERE.parents[3] / (
    "codesign/l1-20261211/cycle-12b-20261212/specialists/image-c-sd-overlap-20261226/"
    "console-cycle-20261227/search/c128/resource-limits/consumer/expert/native/rank-order/table.json"
)


def get(target):
    for name in ("emit.py", "guest.inc", "plan.h", "host.inc"):
        old = subprocess.check_output(
            ["git", "show", f"{PIN}:benchmarks/n64/v6_split_checkpoint/{name}"], cwd=HERE, text=True
        )
        if (DONOR / name).read_text() != old:
            raise ValueError(f"changed checkpoint donor: {name}")
    return subprocess.check_output([sys.executable, "-B", "emit.py", target], cwd=DONOR, text=True)


def local(name):
    return (HERE / name).read_text()


def table():
    obj = json.loads(TABLE.read_text())["entries"]
    for key, data in obj.items():
        assert key in ("288", "420") and len(data) == 625
        assert all(sorted((n >> (j*2)) & 3 for j in range(4)) == [0, 1, 2, 3] for n in data)
    assert obj["420"][460] == 99
    return "\n".join(
        f"static const _Alignas(64) uint8_t table{k}[640] = {{\n" +
        "\n".join("    " + ",".join(map(str,v[i:i+25])) + "," for i in range(0,len(v),25)) +
        "\n};" for k,v in sorted(obj.items())
    ) + "\n"


def guest():
    src = get("guest")
    main = src[:src.index("enum {\n    PI_PAGE =")]
    profile = src[src.index("static pipe_profile profile;"):src.index("static bool reserve_destination(")]
    profile = profile.replace("static volatile uint8_t *pi_destination;\n", "").replace(
        "static uint8_t expected_packet[CAPACITY];\n", ""
    )
    receipt = src[src.index("static void emit_profile("):src.index("typedef struct {\n    unsigned issue, len, wr, join;")]
    main = main.replace("static _Alignas(16) slot returned[MAX_TILES];",
                        "static _Alignas(16) slot returned[MAX_TILES];\nstatic const tile6 *live_weight;\nstatic float *live_output;\nstatic const act6 *live_act;\nstatic const float *live_coefficient;")
    main = main.replace("reduce_tile(actual + i%rows*LANES, &returned[i],\n                packed.q6[i].halves",
                        "reduce_tile(live_output + i%rows*LANES, &returned[i],\n                live_weight[i].halves")
    # Only the N64 driver dereferences live_weights. Host modeling stays on its donor.
    main = main.replace("return p.q6 ? packed.q6[tile].bytes", "return p.q6 ? live_weight[tile].bytes")
    main = main.replace("(const void *)&acts6[slab]", "(const void *)&live_act[slab]")
    main = main.replace("coefficient[i/rows]);", "live_coefficient[i/rows]);")
    return (main + table() + local("plan.h") + profile + receipt + local("guest.inc") + "\n#endif\n").replace(
        "V6CP,", "V6LO,"
    )


if __name__ == "__main__":
    target = sys.argv[1]
    if target == "guest":
        out = guest()
    elif target == "host":
        out = get(target).split("enum {\n    PI_PAGE =", 1)[0] + table() + local("plan.h") + local("host.inc")
    elif target == "rules":
        out = get(target).replace("v6_split_checkpoint", "v6_logical_order").replace(
            "T64 V6 Split CP", "T64 V6 Logical Order"
        )
    else:
        out = get(target)
    print(out)
