"""Generate a timed Verilator simulation of the Image C SD retirement path.

Input is the existing SummerCart64 simulation workspace (rtl-e and sim/chip).
Use --generate-only to build the generated C++ on another host. No gateware
or original model file is written. The filter only runs as a Verilator child.
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def change(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f"unexpected chip bench version at {anchor!r}")
    return text.replace(anchor, replacement)


def source(path):
    data = path.read_bytes()
    if path.name == "n64_reg_bus.sv":
        # Equivalent named wires for the six unsupported modport expressions
        # (the original sim/chip/run.sh uses the same substitution).
        code = data.decode()
        wires = []
        for target in ("flashram", "dd", "cfg"):
            for op in ("read", "write"):
                expr = f"{op} && {target}_select"
                wires.append(f"    wire {target}_{op} = {expr};")
                code = change(code, f".{op}({expr})", f".{op}({target}_{op})")
        anchor = "    modport controller ("
        return change(code, anchor, "\n".join(wires) + "\n" + anchor).encode()
    if path.name == "sd_model.sv":
        # Same start and decrement as the original 40-clock assumption.
        code = change(data.decode(), "busy = 40;", "busy = busy_clocks;")
        # Optional position-specific effective delay. Every job is CMD18
        # followed by CMD12 in the two-window experiment. The completed
        # stop count therefore identifies the next command at decode.
        code = change(code, "cnt = lat;",
                      "cnt = use_service ? service[stops] : lat;")
        anchor = "    int lat ="
        return change(code, anchor, """    bit use_service = 0;
    int service [0:43];
    int busy_clocks = 40;
    initial void'($value$plusargs("CARD_BUSY=%d", busy_clocks));
""" + anchor).encode()
    if path.name == "tb_chip.sv":
        bench = "\n".join((HERE / part).read_text()
                          for part in ("retire.svh", "guest.svh", "mixed.svh"))
        code = change(data.decode(), "    task share_tests;",
                      bench + "\n    string guest_file;\n    task share_tests;")
        anchor = '        if ($test$plusargs("SDL")) begin sd_tests();'
        return change(code, anchor, """        if ($value$plusargs("MIXED=%s", guest_file)) begin
            mixed_suite(guest_file);
            $finish;
        end else if ($value$plusargs("GUEST=%s", guest_file)) begin
            guest_suite(guest_file);
            $finish;
        end else if ($test$plusargs("SDTAIL")) begin
            retirement_suite();
            $finish;
        end else
""" + anchor).encode()
    return data


def filter_inputs(continuation=False, address_plane=False, row_study=False):
    # Verilator --pipe-filter protocol. This avoids a second RTL tree.
    if continuation:
        from follow import extend
    if row_study:
        from row_study import instrument
    for line in sys.stdin:
        args = shlex.split(line)
        if not args:
            continue
        if args[0] != "read" or len(args) != 2:
            raise ValueError(f"unexpected Verilator filter input {line!r}")
        body = source(Path(args[1]))
        if continuation:
            body = extend(Path(args[1]).name, body, change, address_plane=address_plane)
        if row_study:
            body = instrument(Path(args[1]).name, body, change)
        out = sys.stdout.buffer
        out.write(f"Content-Length: {len(body)}\n".encode())
        out.write(body)
        out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fpga", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--row-study", action="store_true",
                        help="allow simulation-only collector size and open-row experiments")
    parser.add_argument("--continuation", action="store_true",
                        help="enable the experimental CMD18 continuation design in this build")
    parser.add_argument("--address-plane", action="store_true",
                        help="decode SDRAM issue addresses in parallel with the command")
    args = parser.parse_args()
    if args.address_plane and not args.continuation:
        parser.error("--address-plane requires --continuation")
    if args.row_study and args.continuation:
        parser.error("the row study uses the Image C card protocol")
    rtl = args.fpga.resolve() / "rtl-e"
    sim = rtl.parent / "sim/chip"
    build = args.build.resolve()
    build.mkdir(exist_ok=True, parents=True)
    interfaces, sources = [], []
    for f in sorted(rtl.rglob("*.sv")):
        if f.name not in ("pll.sv", "sc64_dd_page_ram.sv"):
            (interfaces if f.name.endswith(("scb.sv", "bus.sv")) else sources).append(f)
    models = [sim / name for name in ("models.sv", "sd_model.sv", "dd_page_ram_model.sv", "tb_chip.sv")]
    mode = "--filter-plane" if args.address_plane else "--filter-follow" if args.continuation else "--filter"
    if args.row_study:
        mode = "--filter-rows"
    command = ["verilator", "--cc", "--main", "--exe", "--timing", "-O3",
               "--pipe-filter", shlex.join([sys.executable, "-B", str(HERE / "build.py"), mode]),
               "+define+HAVE_LIST", "+define+HAVE_SHARE", "-Wno-fatal", "-Wno-lint",
               "-Wno-style", "-Wno-TIMESCALEMOD", "-Wno-MULTIDRIVEN",
               "--top-module", "tb_chip", "--Mdir", str(build),
               *interfaces, *sources, *sorted((rtl/"serv").glob("*.v")), *models]
    # Verilator's input cache does not track the Python pipe filter or the
    # included simulation-only RTL. Re-elaborate when using this experiment.
    command.insert(1, "--no-skip-identical")
    subprocess.run(command, cwd=build, check=True)
    if not args.generate_only:
        subprocess.run(["make", "-f", "Vtb_chip.mk", "-j4"], cwd=build, check=True)


if __name__ == "__main__":
    if sys.argv[1:] in (["--filter"], ["--filter-follow"], ["--filter-plane"], ["--filter-rows"]):
        filter_inputs(sys.argv[1] in ("--filter-follow", "--filter-plane"),
                      sys.argv[1] == "--filter-plane", sys.argv[1] == "--filter-rows")
    else:
        main()
