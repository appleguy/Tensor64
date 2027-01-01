# V6 base ROM recipes

Both overlays use the archived ComboA Joint2 V6 guest in
`/Volumes/NVM/T64-build/t64-kernels-scout-ax-comboa-joint2`.
[inputs.zhash](inputs.zhash) lists the four files needed from that directory.
The full image supplies the original preload data. Keep those archived inputs
available. A commit-only rebuild of ComboA Joint2 has not been established.
Preserve this archive directory during cleanup. Use the fleet N64 toolchain (GNU MIPS binutils 2.45), Python 3.10
or newer, and `zhash`.

Run from this recipe directory on a host with the archived inputs and
toolchain mounted. Use new output directories in the project scratch area.

```sh
set -e
recipe=$PWD
base=/Volumes/NVM/T64-build/t64-kernels-scout-ax-comboa-joint2
out=/Volumes/sNVM/agent-work/t64-kernels
(cd "$base" && zhash -c "$recipe/inputs.zhash")
python3 -B "$recipe/rebuild.py" early-a "$out/rebuild-early-a"
python3 -B "$recipe/rebuild.py" claim3speed "$out/rebuild-claim3speed"
(cd "$out/rebuild-early-a" && zhash -c "$recipe/early-a.zhash")
(cd "$out/rebuild-claim3speed" && zhash -c "$recipe/claim3speed.zhash")
```

Early A installs the empty LIST open before the image check, keeping the
existing 133 MHz behavior from the minimal overlay. Claim3speed applies
that overlay first, reserves the upper 4 KiB of RDRAM and installs the
two-slot first-token Q6 claim and early release. Expected instruction words,
link addresses and gap bounds are checked during assembly and application.

The manifests cover the final linked ELF, generic cold ROM and full emulator
ROM. For a preloaded console run use the generic ROM with the ComboA Joint2
fill recipe at `work/rom-preload/fill-ax-comboa-joint2.json` in the Tensor64
workspace. The full ROM is for emulation. Keep the recipe and input/output
manifests in git for each new base.

## Idle output-table read-ahead trial

Run after building Claim3speed. The tool locates the boot ELF using the stripped
ELF from the same ComboA Joint2 archive. Use `--originals` if that archive
is mounted elsewhere. The fill recipe supplies the linked rows
and preview extents. Its zhash is
`3694c9dfd7e03b11f6decfc8e3ca99ec482b10cbe8c3c85847b238c9a2c1a3b5`.

```sh
plan=/Volumes/sNVM/workspaces/Tensor64/work/rom-preload/fill-ax-comboa-joint2.json
python3 -B "$recipe/idle_head.py" "$out/rebuild-claim3speed" "$plan" "$out/rebuild-idle-head"
(cd "$out/rebuild-idle-head" && zhash -c "$recipe/idle-head.zhash")
```

The cold guest offers numbered reads from the output suffix during resident
O projection work. It uses the existing queue and drain. TBDS,ROWS reports
the ready sectors and idle reads. The filled path leaves the idle count at
zero. The optional `--check-demand` build is for the directed Ares check.

## First-token Q6 activation peak trial

Run after building Claim3speed.

```sh
python3 -B "$recipe/q6_peak.py" "$out/rebuild-claim3speed" "$out/rebuild-q6-peak"
(cd "$out/rebuild-q6-peak" && zhash -c "$recipe/q6-peak.zhash")
```

The first-token Q6 activation callback captures the rounded activation's
maximum and subnormal flag in four bands. The Q6 scale hook consumes a
complete record or runs the original scan. The recipe checks the four
patched words, fixed symbols, and unused executable ELF space.
Use the same generic ROM and fill procedure as Claim3speed.

— t64-build (gpt-6.2-sol, medium)
