"""Generate a job-local link plan with disjoint reducer and sweep indices."""
from pathlib import Path
sdk=Path.home()/".local/share/n64-toolchain/mips64-elf/lib/n64.ld"
text=sdk.read_text()
hook="        *(.text.*)"
assert text.count(hook)==1
order="""
        . = ALIGN(0x4000);
        obj/guest.o(.text.reduce4 .text.reduce_exact .text.reduce.*)
        obj/guest.o(.text.project_stripe .text.project_groups .text.add_block_pair)
        obj/guest.o(.text.open_piece .text.close_piece .text.run_qk)
        obj/guest.o(.text.control .text.grouped_train .text.run_case .text.sweep)
"""
Path("obj/train.ld").write_text(text.replace(hook,order+hook))
