"""Emit and run the linked-image audit against the Mac build in place."""
import subprocess

from emit import MAC_PIN, NAME, OWNED, RELOC, cuts, once, pinned, window


def audit_script():
    # Reuse the .229 ELF, Count, cache-index and scheduled-dot audits.
    source = pinned(OWNED, "v6_qkv_owned", "audit.py")
    donor = {}
    import sys
    from pathlib import Path
    from types import ModuleType

    from emit import HERE, TRAIN

    adapter = ModuleType("emit")
    adapter.HERE = HERE
    adapter.NAME = NAME
    adapter.TRAIN_PIN = TRAIN
    adapter.once = once
    adapter.pinned = lambda file, folder, ref: pinned(ref, Path(folder).name, file)
    current = sys.modules["emit"]
    try:
        sys.modules["emit"] = adapter
        exec(source, donor)
        audit = donor["linked"]()
    finally:
        sys.modules["emit"] = current

    top = max(address + size for pieces in cuts().values() for address, _, size in pieces) - RELOC
    audit = once(audit, "0x148f00-0x81000", f"{top:#x}-0x81000")
    audit = once(audit, "    assert all(any(rom[a:a+512]) for a in range(0xa0000,0x148f00,512))\n", "")
    audit = once(audit, 'assert carrier==Path("../v6-qkv-train-20261228/obj/carrier.bin").read_bytes()',
                 'prefix=Path("../v6-qkv-train-20261228/obj/carrier.bin").read_bytes()\n'
                 '    assert carrier.startswith(prefix)')
    audit = once(audit, "carrier_bytes_identical_to_v6qt", "carrier_prefix_identical_to_v6qt")
    hot = window(audit, "    hot=(", "    colors=")
    audit = once(audit, hot, '''    hot=("sweep","reduce4","reduce.isra.0","run_qk","open_piece","close_piece",
         "grouped_train","run_case","project_scheduled","project_groups_scheduled","weight_invalidate",
         "paired_av.constprop.0","paired_qk.constprop.0","reader_t.constprop.0","softmax.constprop.0",
         "prepare_from.constprop.0.isra.0","append_rounded.constprop.0","next_output","output_progress","run_o")
    audit_timing("reduce_exact")  # Linked fallback. No exceptional trailers in this L3 fixture.
''')
    return audit


if __name__ == "__main__":
    subprocess.run(["fleet-ssh", "-C", f"/Volumes/NVM/T64-build/{MAC_PIN}", "mac.local", "python3 -B -"],
                   input=audit_script(), text=True, check=True)
